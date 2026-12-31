import json
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from app import app, db
from app.models import Household
from app.service import ingredient_parsing
from app.service.import_language import importLanguage

LINES = ["For the sauce:", "500 g farine", "Sel et poivre", "2 oignons"]


@pytest.fixture
def household() -> Iterator[Household]:
    with app.app_context():
        db.create_all()
        household = Household(name="test", language="de")
        household.save()
        importLanguage(household.id, "de", bulkSave=True)
        yield household
        db.session.rollback()
        db.drop_all()


@pytest.fixture
def respond(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], list[dict[str, Any]]]:
    """Lets the LLM answer with a text, the returned list contains its calls"""

    def respond(content: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def completion(**kwargs: Any) -> Any:
            calls.append(kwargs)
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", "test")
        monkeypatch.setattr(ingredient_parsing, "completion", completion)
        return calls

    return respond


def answer(*items: tuple[int, str, str], known: str = "", english: str = "") -> str:
    return json.dumps(
        {
            "items": [
                {
                    "line": line,
                    "known": known,
                    "name": name,
                    "english": english,
                    "description": description,
                    "optional": False,
                }
                for line, name, description in items
            ]
        }
    )


def parse(household: Household, language: str = "fr"):
    results = ingredient_parsing.parseIngredients(LINES, household, language)
    return [
        (r.originalText, r.name, r.description, r.item is not None) for r in results
    ]


def test_without_llm(household: Household, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", None)
    assert parse(household) == [
        ("For the sauce:", None, None, False),
        ("500 g farine", "Mehl", "500 g", True),
        ("Sel", "Salz", "", True),
        ("poivre", "Pfeffer", "", True),
        ("2 oignons", "Zwiebel", "2", True),
    ]


def test_llm_answer_is_assigned_by_line(household: Household, respond):
    calls = respond(
        "```json\n"
        + answer(
            (4, "Zwiebel", "2"),
            (3, "Salz", ""),
            (3, "Pfeffer", ""),
            (2, "Mehl", "500 g"),
            (1, "", ""),
            (9, "Zucker", "1 kg"),
        )
        + "\n```"
    )
    assert parse(household) == [
        ("For the sauce:", None, None, False),
        ("500 g farine", "Mehl", "500 g", True),
        ("Sel et poivre (Salz)", "Salz", "", True),
        ("Sel et poivre (Pfeffer)", "Pfeffer", "", True),
        ("2 oignons", "Zwiebel", "2", True),
    ]
    # only similar items are sent, not all items of the household
    [line] = [
        e for e in json.loads(calls[0]["messages"][1]["content"]) if e["line"] == 4
    ]
    assert "Zwiebel" in line["known"]
    assert len(line["known"]) <= 6


def test_skipped_lines_do_not_affect_others(household: Household, respond):
    respond(answer((2, "Dinkelmehl", "500 g")))
    assert parse(household)[1:] == [
        ("500 g farine", "Dinkelmehl", "500 g", False),
        ("Sel", "Salz", "", True),
        ("poivre", "Pfeffer", "", True),
        ("2 oignons", "Zwiebel", "2", True),
    ]


@pytest.mark.parametrize("known,name", [("Mehl", "Mehl"), ("Brot", "Dinkelmehl")])
def test_llm_selects_known_item(household: Household, respond, known: str, name: str):
    # only the suggested items of the line can be selected
    respond(answer((2, "Dinkelmehl", "500 g"), known=known))
    assert parse(household)[1][1] == name


def test_llm_translates_to_english(household: Household, respond):
    respond(answer((4, "Speisezwiebel", "2"), english="onion"))
    assert parse(household)[-1] == ("2 oignons", "Zwiebel", "2", True)


@pytest.mark.parametrize(
    "model,setting,effort",
    [
        ("openai/qwen4", "", None),
        ("openai/qwen4", "low", "low"),
        ("ollama/gemma4", "", "none"),
        ("ollama_chat/gemma4", "medium", "medium"),
    ],
)
def test_reasoning_effort(
    household: Household,
    respond,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    setting: str,
    effort: str | None,
):
    calls = respond(answer((2, "Mehl", "500 g")))
    monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", model)
    monkeypatch.setenv("LLM_REASONING_EFFORT", setting)
    parse(household)
    assert calls[0]["reasoning_effort"] == effort


def test_invalid_llm_answer(household: Household, respond):
    respond("Sorry, I can't do that")
    assert ("2 oignons", "Zwiebel", "2", True) in parse(household)


@pytest.mark.parametrize(
    "nlp_if_en,language,uses_llm",
    [
        (None, "en", True),
        (None, "fr", True),
        ("true", "en-US", False),
        ("true", "fr", True),
        ("true", "", True),
    ],
)
def test_nlp_if_en(
    household: Household,
    respond,
    monkeypatch: pytest.MonkeyPatch,
    nlp_if_en: str | None,
    language: str,
    uses_llm: bool,
):
    monkeypatch.setattr(ingredient_parsing, "NLP_IF_EN", nlp_if_en)
    calls = respond(answer())
    parse(household, language)
    assert bool(calls) == uses_llm
