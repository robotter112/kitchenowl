"""
Finds the items of a household in ingredient lines, independent of the language.

KitchenOwl ships its default items in many languages, and the items created from them
keep their `default_key`, even if they are renamed. Together they are a multilingual
dictionary: "2 cups flour", "500 g de farine" and "3 łyżki mąki" all lead to the item the
household uses for flour. This needs neither a model nor network access.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import pairwise
from math import log
from os.path import exists
from typing import Any

from app.config import APP_DIR, SUPPORTED_LANGUAGES
from app.models import Household, Item
from app.util.ingredient_text import (
    COMMA,
    NOTE,
    NUMBER,
    UNSPACED,
    Word,
    describe_amount,
    normalize,
    similarity,
    split_words,
    stems,
    trigrams,
    without_brackets,
)

TEMPLATES = f"{APP_DIR}/../templates"


@dataclass(frozen=True)
class Term:
    """A name of an item. It has no item if the household does not have it yet."""

    words: tuple[str, ...]
    key: str | None
    item: Item | None = field(compare=False)
    rank: int  # 0 for the names of the household, higher is less specific


@dataclass(frozen=True)
class Line:
    """An ingredient line without its brackets"""

    text: str
    words: list[Word]
    end: int  # of the ingredient, only notes and alternatives follow


@dataclass(frozen=True)
class Hit:
    """A term that was found in a line"""

    term: Term
    start: int
    end: int
    exact: bool
    score: float


@dataclass
class Match:
    """An ingredient of a line, a new item with that name is needed if it has no item"""

    text: str
    name: str
    description: str = ""
    item: Item | None = None


@cache
def _default_items(language: str) -> dict[str, str]:
    """The names of all default items that can be an ingredient by their key"""
    path = f"{TEMPLATES}/l10n/{language}.json"
    if language not in SUPPORTED_LANGUAGES or not exists(path):
        return {}
    with open(f"{TEMPLATES}/attributes.json", encoding="utf-8") as f:
        attributes = json.load(f)["items"]
    with open(path, encoding="utf-8") as f:
        return {
            key: name
            for key, name in json.load(f).get("items", {}).items()
            if attributes.get(key, {}).get("category") != "hygiene"
            and key not in _load_vocabulary()["not_edible"]
        }


@cache
def _default_keys(language: str) -> dict[tuple[str, ...], str]:
    return {_words(name): key for key, name in _default_items(language).items()}


@cache
def _default_stems(language: str) -> set[str]:
    names = _default_keys(language)
    return {stem for name in names if len(name) == 1 for stem in stems(name[0])}


@cache
def _load_vocabulary() -> dict[str, Any]:
    """What the default items don't tell about ingredients, by language"""
    with open(f"{TEMPLATES}/ingredients.json", encoding="utf-8") as f:
        return json.load(f)


def _vocabulary(language: str) -> dict[str, Any]:
    """
    The words for "and" and "or", words like "for" and "with" that start a note, units,
    words for varieties of the same product, and other names of default items. Names
    without a key are products that only sound like a default item, almond milk is no milk.
    """
    languages = _load_vocabulary()["languages"]
    # de_CH extends de
    general = languages.get(language.split("_")[0], {})
    special = languages.get(language, {})
    names = {**general.get("names", {}), **special.get("names", {})}
    return {**general, **special, "names": names}


@cache
def _is_main_word_first(language: str) -> bool:
    """
    Whether the main word is the first one, like in aceite de oliva, or the last one, like
    in olive oil. The default items tell: the main word usually is an item on its own.
    """
    names = _default_keys(language)
    longer = [name for name in names if len(name) > 1]
    first = sum(name[:1] in names for name in longer)
    return first > sum(name[-1:] in names for name in longer)


def _words(text: str) -> tuple[str, ...]:
    return tuple(word.text for word in split_words(text))


def _without_prepositions(words: tuple[str, ...]) -> tuple[str, ...]:
    """Drops short words between others, like the d in huile d'olive"""
    return tuple(
        word
        for i, word in enumerate(words)
        if len(word) > 2 or i in (0, len(words) - 1) or UNSPACED.match(word)
    )


def find_language(code: str | None) -> str | None:
    """Maps a language tag like de-AT to a supported language"""
    languages = {language.lower(): language for language in SUPPORTED_LANGUAGES}
    code = (code or "").replace("-", "_").lower()
    base = code.split("_")[0]
    return (
        languages.get(code)
        or languages.get(base)
        or languages.get({"no": "nb_no", "nb": "nb_no", "zh": "zh_hans"}.get(base, ""))
    )


def detect_language(lines: list[str]) -> str | None:
    """
    The language that knows an ingredient in the most lines. Websites often declare a wrong
    language or none at all.
    """
    found: Counter[str] = Counter()
    for line in lines:
        words = _words(line)
        parts = {words[i : i + size] for size in (2, 3) for i in range(len(words))}
        beginnings = {stem for word in words for stem in stems(word)}
        for language in SUPPORTED_LANGUAGES:
            if not beginnings.isdisjoint(_default_stems(language)) or (
                not parts.isdisjoint(_default_keys(language))
            ):
                found[language] += 1
    return max(found, key=lambda language: found[language]) if found else None


class ItemMatcher:
    """Finds the items of a household in the ingredient lines of a recipe"""

    def __init__(
        self,
        household: Household,
        lines: list[str],
        source_language: str | None = None,
    ):
        self._household_language = household.language or "en"
        detected = detect_language(lines)
        languages = [
            self._household_language,
            detected,
            find_language(source_language),
            "en",
        ]
        self._languages = list(dict.fromkeys(e for e in languages if e))
        self._main_word_first = _is_main_word_first(
            detected or self._household_language
        )
        vocabulary = [_vocabulary(language) for language in self._languages]
        self._and = {normalize(e) for v in vocabulary for e in v.get("and", [])}
        self._or = {normalize(e) for v in vocabulary for e in v.get("or", [])}
        self._notes = {normalize(e) for v in vocabulary for e in v.get("notes", [])}
        self._units = {normalize(e) for v in vocabulary for e in v.get("units", [])}
        self._varieties = {
            normalize(e) for v in vocabulary for e in v.get("varieties", [])
        }
        self._add_terms(Item.all_from_household_by_name(household.id))

    def _add_terms(self, items: list[Item]) -> None:
        by_name = {_words(item.name): item for item in items}
        self._items = {item.default_key: item for item in items if item.default_key}
        for key, name in _default_items(self._household_language).items():
            if _words(name) in by_name:
                self._items.setdefault(key, by_name[_words(name)])
        ingredients = _default_items("en")
        named = [
            (item.name, Term(_words(item.name), item.default_key, item, 0))
            for item in items
            if not item.default_key or item.default_key in ingredients
        ]
        for rank, language in enumerate(self._languages, 1):
            names = [(name, key) for key, name in _default_items(language).items()]
            names += _vocabulary(language)["names"].items()
            named += [
                (name, Term(_words(name), key, self._items.get(key), rank))
                for name, key in names
            ]
        terms = [term for _, term in named]
        # nata agria (crème fraîche) is also called nata agria
        terms += [
            replace(term, words=_words(without_brackets(name)))
            for name, term in named
            if "(" in name
        ]
        terms += [replace(e, words=_without_prepositions(e.words)) for e in terms]

        self._terms: dict[tuple[str, ...], Term] = {}
        # corn starch and cornstarch are the same
        self._without_spaces: dict[str, Term] = {}
        for term in terms:
            if term.words:
                self._terms.setdefault(term.words, term)
                self._without_spaces.setdefault("".join(term.words), term)

        self._by_prefix: dict[str, list[tuple[Term, int]]] = defaultdict(list)
        self._by_trigram: dict[str, list[Term]] = defaultdict(list)
        used_by: dict[str, set[str]] = defaultdict(set)
        for term in self._terms.values():
            for position, word in enumerate(term.words):
                self._by_prefix[word[:3]].append((term, position))
                used_by[word].add(term.key or self._name(term))
            if term.item:
                for trigram in {t for word in term.words for t in trigrams(word)}:
                    self._by_trigram[trigram].append(term)
        # rare words tell more about an ingredient: feta says more than cheese
        self._weights = {
            word: log((len(self._terms) + 1) / len(names))
            for word, names in used_by.items()
        }

    def match_lines(self, lines: list[str]) -> list[list[Match]]:
        """The ingredients of every line. Headings have none."""
        matches = [
            [] if line.rstrip().endswith(":") else self.match(line) for line in lines
        ]
        # the known ingredients reveal more units: EL in 2 EL Mehl
        units = self._units | {
            words[0]
            for found in matches
            for match in found
            if (number := NUMBER.search(match.description))
            and (words := _words(match.description[number.end() :]))
        }
        return [
            found or self._describe_unknown(line, units)
            for line, found in zip(lines, matches)
        ]

    def match(self, line: str) -> list[Match]:
        """The known ingredients of a line, more than one for salt and pepper"""
        content = self._read(line)
        parts: list[Hit] = []
        for hit in self._find_hits(content):
            if all(self._find_separator(content, hit, part) for part in parts):
                parts.append(hit)
        parts.sort(key=lambda hit: hit.start)

        separators = [
            self._find_separator(content, a, b) or (0, 0) for a, b in pairwise(parts)
        ]
        starts = [0, *(end for _, end in separators)]
        ends = [*(start for start, _ in separators), len(line)]
        return [
            Match(
                line[start:end].strip(),
                self._name(hit.term, line[hit.start : hit.end]),
                describe_amount(line[start : hit.start], line[hit.end : end]),
                hit.term.item,
            )
            for hit, start, end in zip(parts, starts, ends)
        ]

    def match_name(self, name: str, english: str = "", selected: str = "") -> Match:
        """
        The item for the name of an ingredient, without any amount or note. An LLM can
        also tell its English name, which leads to the default items from every language,
        and which one of the suggested items it selected.
        """
        by_selection = self._find_term(selected)
        by_english = self._find_term(english)
        by_name = self._find_term(name)
        if by_selection and by_selection.item and not by_selection.key:
            terms = [by_selection]  # the household created this item itself
        elif self._is_other_product(english):
            terms = [by_name]
        elif by_selection and by_name and by_selection.item is by_name.item:
            terms = [by_selection]
        else:
            terms = [by_english, by_selection, by_name]
        found = [term for term in terms if term]
        if not found:
            return Match(name, name)
        term = next((term for term in found if term.item), found[0])
        return Match(name, self._name(term, name), item=term.item)

    def suggest(self, line: str, limit: int = 6) -> list[str]:
        """The names of the items that are most similar to a line, the best one first"""
        content = self._read(line)
        shared = Counter(
            term
            for trigram in {t for word in content.words for t in trigrams(word.text)}
            for term in self._by_trigram.get(trigram, [])
        )
        similar = sorted(
            shared,
            key=lambda term: -shared[term] / sum(len(trigrams(w)) for w in term.words),
        )
        terms = [hit.term for hit in self._find_hits(content)] + similar[:limit]
        names = [self._name(term) for term in terms if term.item or term.key]
        return list(dict.fromkeys(names))[:limit]

    def _find_term(self, name: str) -> Term | None:
        """
        The term for a complete name: salted butter is found as butter, but tomato soup is
        not found as tomato
        """
        line = self._read(name)
        for hit in self._find_hits(line):
            rest = [
                word.text
                for word in line.words
                if not hit.start <= word.start < hit.end
                and (len(word.text) > 2 or UNSPACED.match(word.text))
            ]
            if self._varieties.issuperset(rest):
                return hit.term
        return None

    def _is_other_product(self, name: str) -> bool:
        """Whether a name only sounds like a default item, almond milk is no milk"""
        hits = self._find_hits(self._read(name))
        return bool(hits) and not (hits[0].term.item or hits[0].term.key)

    def _name(self, term: Term, text: str = "") -> str:
        """How the household calls the item of a term, or the text if it is unknown"""
        if term.item:
            return term.item.name
        name = _default_items(self._household_language).get(term.key or "")
        return name or _capitalize(text or " ".join(term.words))

    def _read(self, line: str) -> Line:
        text = without_brackets(line)
        words = split_words(text)
        note = NOTE.search(text)
        ends = [note.start()] if note else []
        # the first word is no note: for frying: 2 tbsp oil
        ends += [
            word.start for word in words[1:] if word.text in self._or | self._notes
        ]
        return Line(text, words, min(ends, default=len(text)))

    def _find_hits(self, line: Line) -> list[Hit]:
        """All terms in a line, the best one first"""
        positions: dict[Term, list[list[int]]] = {}
        for i, word in enumerate(line.words):
            for term, position in self._by_prefix.get(word.text[:3], []):
                if similarity(word.text, term.words[position], len(term.words) > 1):
                    found = positions.setdefault(term, [[] for _ in term.words])
                    found[position].append(i)
        hits = [
            hit
            for term, found in positions.items()
            for indices in _combine(found)
            if (hit := self._rate(line, term, indices))
        ]
        hits += self._find_other_spelling(line)
        if not hits:
            return self._find_in_any_language(line)

        # chá is tea, but a unit in colher de chá
        hits = [
            hit for hit in hits if not self._units.issuperset(hit.term.words)
        ] or hits
        # beef is known, so it is no other form of beer
        exact = {(hit.start, hit.end) for hit in hits if hit.exact}
        hits = [hit for hit in hits if hit.exact or (hit.start, hit.end) not in exact]
        # the main word decides: cebollas dulces are onions, not sweets
        ends = [word.start for word in line.words if word.text in self._and]
        end = min([line.end, *ends])
        main = [hit for hit in hits if hit.end <= end] or hits
        if self._main_word_first:
            start = min((hit.start for hit in main), default=0)
            main = [hit for hit in main if hit.start == start]
        else:
            end = max((hit.end for hit in main), default=0)
            main = [hit for hit in main if hit.end == end]
        hits = [
            replace(hit, score=hit.score * 1.4) if hit in main else hit for hit in hits
        ]
        return sorted(hits, key=lambda hit: -hit.score)

    def _rate(self, line: Line, term: Term, indices: list[int]) -> Hit | None:
        """Rates how well a term fits to the words with the given indices"""
        used = [line.words[i] for i in indices]
        start = min(word.start for word in used)
        end = max(word.end for word in used)
        between = [
            line.words[i].text
            for i in range(min(indices), max(indices))
            if i not in indices
        ]
        # chicken or vegetable broth is chicken broth
        if len(between) == 2 and between[0] in self._or | self._and:
            between = []
        if between and (
            # pepper from the mill is no pepper mill
            indices != sorted(indices)
            # shredded mozzarella cheese is mozzarella, not shredded cheese
            or any(len(word) > 2 and word in self._weights for word in between)
            or UNSPACED.match(used[0].text)
        ):
            return None
        if len(used) == 1 and (
            # an abbreviated unit like cuil.
            (end - start <= 5 and re.match(r"\.\s*\w", line.text[end:]))
            # a single character is part of many other words
            or (UNSPACED.match(used[0].text) and _is_enclosed(line.text, start, end))
        ):
            return None

        score = sum(
            self._weights[name] * similarity(word.text, name, len(used) > 1)
            for word, name in zip(used, term.words)
        )
        score *= len(used) / (len(used) + sum(len(word) > 2 for word in between))
        score *= 1 - term.rank / 50
        if start >= line.end:
            score /= 2
        exact = all(word.text == name for word, name in zip(used, term.words))
        return Hit(term, start, end, exact, score)

    def _find_other_spelling(self, line: Line) -> list[Hit]:
        """Finds cornstarch as corn starch and the other way round"""
        hits: list[Hit] = []
        for part in [*((word,) for word in line.words), *pairwise(line.words)]:
            words = tuple(word.text for word in part)
            term = self._without_spaces.get("".join(words))
            if term and words not in self._terms and not UNSPACED.match(words[0]):
                score = sum(self._weights[word] for word in term.words) * len(words)
                hits.append(Hit(term, part[0].start, part[-1].end, True, score))
        return hits

    def _find_in_any_language(self, line: Line) -> list[Hit]:
        """
        Languages share many words. Kakaopulver is no German default item, but a Swedish
        and a Danish one. The majority of the languages decides what it is.
        """
        words = [word for word in line.words if word.start < line.end]
        for size in (3, 2, 1):
            for i in range(len(words) - size + 1):
                part = words[i : i + size]
                name = tuple(word.text for word in part)
                if sum(len(word) for word in name) < 4:
                    continue
                keys = Counter(
                    key
                    for language in SUPPORTED_LANGUAGES
                    if (key := _default_keys(language).get(name))
                )
                if keys:
                    key = keys.most_common(1)[0][0]
                    term = Term(name, key, self._items.get(key), 1)
                    return [Hit(term, part[0].start, part[-1].end, True, 1)]
        return []

    def _find_separator(self, line: Line, a: Hit, b: Hit) -> tuple[int, int] | None:
        """The start and end of what separates two different ingredients, if they are"""
        if a.start > b.start:
            a, b = b, a
        if a.end > b.start or self._name(a.term) == self._name(b.term):
            return None
        words = [word for word in line.words if a.end <= word.start < b.start]
        separators = [m.span() for m in COMMA.finditer(line.text, a.end, b.start)]
        separators += [(w.start, w.end) for w in words if w.text in self._and]
        if not separators or any(word.text in self._or for word in words):
            return None
        start, end = min(separators)[0], max(separators)[1]
        # 1 tsp salt and pepper and 1 onion, 2 carrots are two ingredients each, but
        # 100 g tomatoes, dried, in oil is only one
        joined = normalize(line.text[a.end : b.start].strip()) in self._and | {"&", "+"}
        has_amount = NUMBER.search(line.text, end, b.start)
        if NUMBER.search(line.text) and not joined and not has_amount:
            return None
        return start, end

    def _describe_unknown(self, line: str, units: set[str]) -> list[Match]:
        """A new item for a line without a known ingredient"""
        text = without_brackets(line)
        words = split_words(text)
        if not words or text.rstrip().endswith(":"):
            return []
        if UNSPACED.match(words[0].text):
            parts = [m for m in re.finditer(r"\S+", text) if not NUMBER.search(m[0])]
            part = parts[0 if self._main_word_first else -1] if parts else None
            start, end = part.span() if part else (0, len(text))
        else:
            number = NUMBER.search(text)
            has_amount = number is not None and number.start() < words[0].start
            while len(words) > 1 and (
                text[words[0].end] == "."
                or (has_amount and len(words[0].text) <= 2)
                or any(similarity(words[0].text, unit) for unit in units)
            ):
                words.pop(0)
            start = words[0].start
            ends = [
                m for m in (NOTE.search(text, start), NUMBER.search(text, start)) if m
            ]
            end = min((m.start() for m in ends), default=len(text))
        name = _capitalize(" ".join(text[start:end].split()).strip(" .:*-–—'’"))[:128]
        return [Match(line, name, describe_amount(line[:start], line[end:]))]


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def _combine(positions: list[list[int]]) -> list[list[int]]:
    """Selects one index for every word, close to each other, from where they were found"""
    combinations: list[list[int]] = []
    for first in positions[0]:
        indices = [first]
        for options in positions[1:]:
            free = [i for i in options if i not in indices]
            if free:
                indices.append(min(free, key=lambda i: abs(i - indices[-1])))
        if len(indices) == len(positions):
            combinations.append(indices)
    return combinations


def _is_enclosed(text: str, start: int, end: int) -> bool:
    """Whether another character of a script without spaces is next to the text"""
    return bool(UNSPACED.search(text[max(0, start - 1) : start] + text[end : end + 1]))
