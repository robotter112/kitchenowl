"""Reads the words and the amount of an ingredient line, independent of its language"""

import re
import unicodedata
from dataclasses import dataclass

from app.util.normalize_item_name import unaccent

NUMBER = re.compile(r"[\d¼-¾⅐-⅞]")
BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# a comma that is not part of a number
COMMA = re.compile(r"(?<!\d),|,(?!\d)|[;+&،、，]")
# starts a note or an alternative: a comma, a dash, an open bracket or butter/margarine
NOTE = re.compile(COMMA.pattern + r"|\s[-–—]\s|[(\[]|(?<=[^\W\d])/(?=[^\W\d])")
# scripts that are written without spaces, every character counts as a word
UNSPACED = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]")
VOWELS = set("aeiouyαεηιουωаеиоуыэюяєі")


@dataclass(frozen=True)
class Word:
    text: str  # normalized
    start: int
    end: int


def normalize(text: str) -> str:
    """Removes case and accents. Short words keep them: thé is tea but the is not."""
    text = text.casefold()
    # NFC puts the parts of Korean syllables together again
    plain = unicodedata.normalize("NFC", unaccent(text) or "").casefold()
    return plain if len(plain) > 3 else text


def without_brackets(text: str) -> str:
    """Blanks everything in brackets but keeps the position of the rest"""
    blank = BRACKETS.sub(lambda match: " " * len(match.group()), text)
    # brackets can contain others
    return blank if blank == text else without_brackets(blank)


def split_words(text: str) -> list[Word]:
    words: list[Word] = []
    start: int | None = None
    for i, char in enumerate(text + " "):
        unspaced = UNSPACED.match(char)
        if unicodedata.category(char)[0] in "LM" and not unspaced:
            start = i if start is None else start
            continue
        if start is not None:
            words.append(Word(normalize(text[start:i]), start, i))
            start = None
        if unspaced:
            words.append(Word(char, i, i + 1))
    return words


def similarity(a: str, b: str, loose: bool = False) -> float:
    """
    1 for the same word, a bit less if only the ending differs and 0 for different words.
    An ending can be added (onion, onions) or a vowel replaced (oliwa, oliwy). More of it
    can differ if loose (pecilnega, pecilni), which needs other words that match as well.
    """
    if a == b:
        return 1
    if a.endswith("ed") != b.endswith("ed"):
        return 0  # toasted hazelnuts are no toast
    shorter, longer = min(len(a), len(b)), max(len(a), len(b))
    stem = next((i for i in range(shorter) if a[i] != b[i]), shorter)
    changed = len(a) + len(b) - 2 * stem
    if stem == shorter:
        # pepperoni is no pepper, but domatesler are domates
        is_same = stem >= 3 and changed <= min(stem // 2, 3 if stem > 6 else 2)
    else:
        is_same = {a[stem], b[stem]} <= VOWELS and (
            (stem >= 3 and changed <= 2) or (stem >= 4 and changed <= 3)
        )
    if is_same:
        return 1 - 0.4 * changed / longer
    return 0.6 if loose and stem >= 4 and longer - stem <= 3 else 0


def stems(word: str) -> set[str]:
    """The beginnings of a word that other forms of it could have in common with it"""
    return {word, *(word[:end] for end in range(max(4, len(word) - 2), len(word)))}


def trigrams(word: str) -> set[str]:
    return {word[i : i + 3] for i in range(max(1, len(word) - 2))}


def describe_amount(before: str, after: str) -> str:
    """The amount of an ingredient from the text before and after its name"""
    after = without_brackets(after)
    number = NUMBER.search(after)
    if number and not NUMBER.search(before):
        return after[number.start() :].strip(" ,;:-–—")
    # drop a preposition like the de in 350 g de tomates, but not the unit in 350 g
    words = split_words(before)
    if (
        words
        and len(words[-1].text) <= 2
        and not UNSPACED.match(words[-1].text)
        and not before[words[-1].end :].strip(" '’")
    ):
        rest = before[: words[-1].start].rstrip()
        if rest and not NUMBER.match(rest[-1]):
            before = rest
    return before.strip(" ,;:-–—('’")
