# AI & Ingredient Parsing

When a recipe is imported from a website, KitchenOwl gets a list of raw ingredient lines (like `3 cloves garlic`, `500 g de farine` or `2 Zwiebeln, gewürfelt`) and finds the matching items of your household.

This works out of the box, without a model or an API key. KitchenOwl knows its default items in more than 30 languages and uses them as a dictionary. The recipe can be in another language than your household: `farine`, `flour` and `Mehl` all find the item you use for flour, even if you renamed it. An ingredient that is not known yet is suggested as a new item.

Optionally, you can configure a Large Language Model (LLM) via [LiteLLM](https://docs.litellm.ai/docs/providers). It understands ingredients that are not in the dictionary, translates new items into your household language, and keeps an eye on details like optional ingredients. Lines the LLM does not answer correctly fall back to the built-in detection.

Only the ingredient lines and a few similar item names per line are sent to the LLM, which fits into the default context of Ollama (4096 tokens). Very small models can be worse than the built-in detection, so compare the results before you keep one.

The same LLM configuration also enables the **AI recipe generator** ("AI" button when adding recipes), which can be turned off with `LLM_RECIPE_GENERATION: "false"`. If you want to use the built-in detection for English recipes and the LLM only for other languages, set `NLP_IF_EN: "true"`.

!!! tip "Improve your language"
    Is a common ingredient of your language not detected? Everything KitchenOwl knows about a language besides the default items is in [`backend/templates/ingredients.json`](https://github.com/TomBursch/kitchenowl/blob/main/backend/templates/ingredients.json): units, words like *and*, *or* and *for*, and other names of the default items. No programming is required to add a word.

## OpenAI

```yml
environment:
  LLM_MODEL: gpt-4o-mini
  OPENAI_API_KEY: your-api-key
```

## Ollama

Ollama is a locally hosted LLM. You can also run it on a remote host (e.g. your desktop), and when the host is unreachable KitchenOwl automatically falls back to the built-in detection. Prefix the model name with `ollama/`:

```yml
environment:
  LLM_MODEL: ollama/llama3.1
  LLM_API_URL: http://localhost:11434
```

## OpenRouter

Prefix the model name with `openrouter/`:

```yml
environment:
  LLM_MODEL: openrouter/mistralai/mistral-large
  LLM_API_URL: https://openrouter.ai/api/v1
  OPENROUTER_API_KEY: your-api-key
```

## OpenAI-Compatible API

You can connect to any OpenAI-compatible server (such as vLLM, llama.cpp, LM Studio, LocalAI, or a LiteLLM proxy) by prefixing `LLM_MODEL` with `openai/` and pointing `LLM_API_URL` at your endpoint:

```yml
environment:
  LLM_MODEL: openai/my-model-name
  LLM_API_URL: http://localhost:8000/v1
  OPENAI_API_KEY: your-api-key # Use a placeholder like "not-needed" if auth is disabled
```

## Thinking Models

Many models think before they answer. This takes most of the time of an import, but it hardly matters for the ingredients: with Qwen4 35B a recipe takes 0.6 instead of 3.3 seconds without thinking, and 98% instead of 99% of the ingredients are assigned to the right item. You can turn it off with:

```yml
environment:
  LLM_REASONING_EFFORT: none
```

Some models ignore `none` or don't accept it, try `low` for them. With Ollama it is `none` by default, because thinking can take minutes on a local GPU. The AI recipe generator and the import of websites without recipe data are not affected. They need the thinking for good results.

## Other Providers

KitchenOwl uses [LiteLLM](https://github.com/BerriAI/litellm), so any provider supported by LiteLLM (such as Anthropic, Google Gemini, Mistral, Groq, Azure, AWS Bedrock, and more) can be configured by setting `LLM_MODEL` and the provider's corresponding API key environment variable.

See the [LiteLLM Providers documentation](https://docs.litellm.ai/docs/providers) for model prefixes and required environment variables.
