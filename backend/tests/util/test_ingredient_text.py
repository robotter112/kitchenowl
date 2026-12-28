import pytest

from app.util.ingredient_text import (
    describe_amount,
    similarity,
    split_words,
    without_brackets,
)


@pytest.mark.parametrize(
    "text,words",
    [
        ("500 g Crème fraîche", ["g", "creme", "fraiche"]),
        ("6 c.à.s d'huile d'olive", ["c", "à", "s", "d", "huile", "d", "olive"]),
        ("300 g Weißkohl", ["g", "weisskohl"]),
        ("250克 奶油", ["克", "奶", "油"]),
        ("½", []),
        # short words keep their accents: tea in French, an article in English
        ("Thé the", ["thé", "the"]),
    ],
)
def test_split_words(text: str, words: list[str]):
    assert [word.text for word in split_words(text)] == words


def test_split_words_keeps_korean_syllables():
    assert [word.text for word in split_words("월계수잎 3장")] == ["월계수잎", "장"]


def test_split_words_keeps_the_position():
    word = split_words("2 Äpfel, geschält")[0]
    assert "2 Äpfel, geschält"[word.start : word.end] == "Äpfel"


@pytest.mark.parametrize(
    "a,b",
    [
        ("onion", "onions"),
        ("limon", "limones"),
        ("oliwa", "oliwy"),
        ("maslinovo", "maslinovog"),
        ("ντοματα", "ντοματες"),
    ],
)
def test_similarity_ignores_the_ending(a: str, b: str):
    assert 0 < similarity(a, b) < similarity(a, a) == 1


@pytest.mark.parametrize(
    "a,b",
    [
        ("beef", "beer"),
        ("milk", "mild"),
        ("quarts", "quark"),
        ("tomaten", "tomatensaft"),
        ("sal", "salsa"),
        ("ei", "eis"),
        ("toasted", "toast"),
        ("pecilnega", "pecilni"),
    ],
)
def test_similarity_of_different_words(a: str, b: str):
    assert similarity(a, b) == 0


def test_loose_similarity():
    assert 0 < similarity("pecilnega", "pecilni", loose=True) < 1
    assert similarity("tablespoon", "table", loose=True) == 0
    assert similarity("juiced", "juice", loose=True) == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2 (12 inch) crusts", "2           crusts"),
        ("lime (juiced (to taste))", "lime                    "),
        ("salt", "salt"),
    ],
)
def test_without_brackets(text: str, expected: str):
    assert without_brackets(text) == expected


@pytest.mark.parametrize(
    "before,after,amount",
    [
        ("350 g de ", "", "350 g"),
        ("350 g d'", "", "350 g"),
        ("350 g ", ", geschält", "350 g"),
        ("", " 1 kilogram", "1 kilogram"),
        ("", " - 4 шт. (цедра)", "4 шт."),
        ("1 (15 oz) can ", "", "1 (15 oz) can"),
        ("", " ($0.37)", ""),
        ("", "", ""),
    ],
)
def test_describe_amount(before: str, after: str, amount: str):
    assert describe_amount(before, after) == amount
