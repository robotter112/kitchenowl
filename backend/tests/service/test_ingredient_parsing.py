import litellm

from app.service import ingredient_parsing


def _capture(monkeypatch):
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda *a, **k: calls.append(k))
    return calls


def test_completion_passes_reasoning_effort_when_configured(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setattr(ingredient_parsing, "LLM_REASONING_EFFORT", "none")

    ingredient_parsing.completion(model="ollama/gemma4", messages=[])

    assert calls[0]["reasoning_effort"] == "none"


def test_completion_omits_reasoning_effort_by_default(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setattr(ingredient_parsing, "LLM_REASONING_EFFORT", None)

    ingredient_parsing.completion(model="ollama/gemma4", messages=[])

    assert "reasoning_effort" not in calls[0]


def test_completion_keeps_explicit_reasoning_effort(monkeypatch):
    calls = _capture(monkeypatch)
    monkeypatch.setattr(ingredient_parsing, "LLM_REASONING_EFFORT", "none")

    ingredient_parsing.completion(
        model="ollama/gemma4", messages=[], reasoning_effort="high"
    )

    assert calls[0]["reasoning_effort"] == "high"
