import json
from collections.abc import Iterator
from types import SimpleNamespace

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


def parse(household: Household):
    results = ingredient_parsing.parseIngredients(LINES, household, "fr")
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


@pytest.mark.parametrize("answer", ["Sorry, I can't do that", '{"items": []}'])
def test_invalid_llm_answer(
    household: Household, monkeypatch: pytest.MonkeyPatch, answer: str
):
    message = SimpleNamespace(content=answer)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", "test")
    monkeypatch.setattr(ingredient_parsing, "completion", lambda **_: response)
    assert ("2 oignons", "Zwiebel", "2", True) in parse(household)


def test_llm_names_are_matched(household: Household, monkeypatch: pytest.MonkeyPatch):
    names = ["Sauce", "farine", "Salz", "Schalottenmarmelade"]
    items = [{"name": name, "description": "1", "optional": False} for name in names]
    message = SimpleNamespace(content=json.dumps({"items": items}))
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", "test")
    monkeypatch.setattr(ingredient_parsing, "completion", lambda **_: response)
    assert parse(household)[1:] == [
        ("500 g farine", "Mehl", "1", True),
        ("Sel et poivre", "Salz", "1", True),
        ("2 oignons", "Schalottenmarmelade", "1", False),
    ]
