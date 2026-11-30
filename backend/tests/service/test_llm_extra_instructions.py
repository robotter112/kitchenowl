import json
from types import SimpleNamespace

from app.service import ingredient_parsing


def test_extra_instructions_unset_keeps_prompt(monkeypatch):
    monkeypatch.setattr(ingredient_parsing, "LLM_EXTRA_INSTRUCTIONS", None)

    assert ingredient_parsing.withExtraInstructions("prompt") == "prompt"


def test_extra_instructions_are_appended(monkeypatch):
    monkeypatch.setattr(
        ingredient_parsing, "LLM_EXTRA_INSTRUCTIONS", "- Bacon -> Speck"
    )

    result = ingredient_parsing.withExtraInstructions("prompt")

    assert result.startswith("prompt")
    assert result.rstrip().endswith("- Bacon -> Speck")


def test_parse_llm_sends_extra_instructions(monkeypatch):
    sent = []

    def fake_completion(**kwargs):
        sent.append(kwargs["messages"][0]["content"])
        items = [
            {
                "name": "Speck",
                "description": "8",
                "optional": False,
                "original_text": "8 Bacon",
            }
        ]
        message = SimpleNamespace(content=json.dumps({"items": items}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(ingredient_parsing, "LLM_MODEL", "ollama/test")
    monkeypatch.setattr(
        ingredient_parsing, "LLM_EXTRA_INSTRUCTIONS", "- Bacon -> Speck"
    )
    monkeypatch.setattr(ingredient_parsing, "completion", fake_completion)

    result = ingredient_parsing.parseLLM(["8 Bacon"], "de")

    assert "- Bacon -> Speck" in sent[0]
    assert result[0].name == "Speck"
