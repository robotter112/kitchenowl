from collections.abc import Generator
import json
import os
import re
from typing import Any, cast

from flask import current_app

from app.config import SUPPORTED_LANGUAGES
from app.models import Household, Item
from app.service.item_matching import ItemMatcher

LLM_MODEL = os.getenv("LLM_MODEL")
LLM_API_URL = os.getenv("LLM_API_URL")
NLP_IF_EN = os.getenv("NLP_IF_EN")


def completion(*args, **kwargs):
    # litellm takes about 260 MB of memory once imported, and many instances
    # never configure an LLM: import it on the first call only.
    from litellm import completion as litellm_completion

    return litellm_completion(*args, **kwargs)


def _reasoning_effort() -> str | None:
    """
    Assigning ingredients needs no long thinking. Models on Ollama think by default,
    which takes minutes on a local GPU.
    """
    default = "none" if (LLM_MODEL or "").startswith("ollama") else None
    return os.getenv("LLM_REASONING_EFFORT") or default


INGREDIENT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "line": {"type": "integer"},
                    "known": {"type": "string"},
                    "name": {"type": "string"},
                    "english": {"type": "string"},
                    "description": {"type": "string"},
                    "optional": {"type": "boolean"},
                },
                "required": [
                    "line",
                    "known",
                    "name",
                    "english",
                    "description",
                    "optional",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["items"],
    "additionalProperties": False,
}


class IngredientParsingResult:
    originalText: str | None = None
    name: str | None = None
    description: str | None = None
    optional: bool = False
    item: Item | None = None

    def __init__(
        self,
        original_text,
        name,
        description,
        optional: bool = False,
        item: Item | None = None,
    ):
        self.originalText = original_text
        self.name = name
        self.description = description
        self.optional = optional
        self.item = item

    def __str__(self):
        return f"{self.originalText} -> {self.name} ({self.description})"


def parseLLM(
    ingredients: list[str], household: Household, matcher: ItemMatcher
) -> dict[int, list[IngredientParsingResult]]:
    """
    Returns the ingredients by the index of their line. Lines the model skipped are
    missing, so a single mistake does not affect the other lines.
    """
    language = SUPPORTED_LANGUAGES.get(
        household.language or "", "the same language as the input"
    )
    systemMessage = f"""
You are an ingredient parser for the recipe app KitchenOwl. The user sends the numbered ingredient lines of a recipe. Return only JSON matching this schema:
{json.dumps(INGREDIENT_SCHEMA)}

- Every line has one item. If a line needs several ingredients (salt and pepper), it has one item for each of them. If it offers alternatives (butter or margarine), use only the first
- line: the number of the line
- known: the item of the "known" list of the line that is the same product, copied exactly. Whoever buys it must have the right ingredient for the recipe: pepper is right for ground black pepper and sugar for granulated sugar, but milk is wrong for almond milk, chicken for duck and sauce for marinara sauce. Empty if none of them is right
- name: the ingredient to buy in {language}, singular, without amount and preparation. Empty if the line is no ingredient, like a heading
- english: the common English name of the ingredient, without amount and preparation
- description: the amount and unit as written in the line (e.g. "200 g" or "2"), empty if there is none
- optional: true only for garnishes or optional extras

Return only JSON and nothing else.
"""
    known = [matcher.suggest(text) for text in ingredients]
    lines = [
        {"line": i, "text": text, "known": names}
        for i, (text, names) in enumerate(zip(ingredients, known), 1)
    ]

    response = completion(
        model=cast(str, LLM_MODEL),
        api_base=LLM_API_URL,
        messages=[
            {"role": "system", "content": systemMessage},
            {"role": "user", "content": json.dumps(lines, ensure_ascii=False)},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ingredients",
                "strict": True,
                "schema": INGREDIENT_SCHEMA,
            },
        },
        reasoning_effort=_reasoning_effort(),
        drop_params=True,
    )
    content = response.choices[0].message.content
    # tolerate providers that ignore response_format and wrap the JSON in text or code fences
    data = json.loads(content[content.find("{") : content.rfind("}") + 1])

    parsed: dict[int, list[IngredientParsingResult]] = {}
    for item in data.get("items") or []:
        number = item.get("line")
        if not isinstance(number, int) or not 0 < number <= len(ingredients):
            continue
        results = parsed.setdefault(number - 1, [])
        name = str(item.get("name") or "").strip()[:128]
        if name:
            selected = str(item.get("known") or "")
            match = matcher.match_name(
                name,
                str(item.get("english") or ""),
                selected if selected in known[number - 1] else "",
            )
            results.append(
                IngredientParsingResult(
                    ingredients[number - 1],
                    match.name,
                    str(item.get("description") or ""),
                    bool(item.get("optional")),
                    match.item,
                )
            )
    for results in parsed.values():
        if len(results) > 1:
            for result in results:
                result.originalText = f"{result.originalText} ({result.name})"
    return parsed


def parseIngredientsStream(
    ingredients: list[str],
    household: Household,
    sourceLanguageCode: str | None = None,
) -> Generator[dict[str, Any], None, list[IngredientParsingResult]]:
    if not ingredients:
        return []
    yield {"status": "detecting_ingredients"}
    matcher = ItemMatcher(household, ingredients, sourceLanguageCode)
    parsed: dict[int, list[IngredientParsingResult]] = {}

    if LLM_MODEL and not (NLP_IF_EN and re.match(r"^en", sourceLanguageCode or "")):
        yield {"status": "detecting_ingredients_ai"}
        try:
            parsed = parseLLM(ingredients, household, matcher)
        except Exception:
            current_app.logger.exception("Error parsing ingredients")

    results: list[IngredientParsingResult] = []
    for i, matches in enumerate(matcher.match_lines(ingredients)):
        results += parsed.get(
            i,
            [
                IngredientParsingResult(m.text, m.name, m.description, item=m.item)
                for m in matches
            ],
        ) or [IngredientParsingResult(ingredients[i], None, None)]
    return results


def parseIngredients(
    ingredients: list[str],
    household: Household,
    sourceLanguageCode: str | None = None,
) -> list[IngredientParsingResult]:
    gen = parseIngredientsStream(ingredients, household, sourceLanguageCode)
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value
