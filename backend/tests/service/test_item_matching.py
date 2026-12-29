import json
from collections.abc import Callable, Iterator
from functools import cache

import pytest

from app import app, db
from app.config import SUPPORTED_LANGUAGES
from app.models import Household, Item
from app.service.import_language import importLanguage
from app.service.item_matching import (
    TEMPLATES,
    ItemMatcher,
    _default_items,
    detect_language,
    find_language,
)

GetHousehold = Callable[[str], Household]


def import_household(language: str) -> Household:
    household = Household(name=language, language=language)
    household.save()
    importLanguage(household.id, language, bulkSave=True)
    return household


@pytest.fixture(scope="module", autouse=True)
def database() -> Iterator[None]:
    with app.app_context():
        db.create_all()
        yield
        db.session.rollback()
        db.drop_all()


@pytest.fixture(scope="module")
def get_household() -> Callable[[str], Household]:
    """Households that must not be changed, importing the default items takes a while"""
    return cache(import_household)


def match(household: Household, *lines: str) -> list[list[tuple[str | None, str]]]:
    """The default key of the item and the description of all ingredients per line"""
    return [
        [(m.item.default_key if m.item else None, m.description) for m in matches]
        for matches in ItemMatcher(household, list(lines)).match_lines(list(lines))
    ]


@pytest.mark.parametrize(
    "language,line,key,description",
    [
        ("cs", "140 g máslo, změklé", "butter", "140 g"),
        ("da", "4 dl mælk", "milk", "4 dl"),
        ("de", "2 Zwiebel(n), gewürfelt", "onion", "2"),
        ("de", "100 g Tomaten, getrocknet, in Öl", "dried_tomatoes", "100 g"),
        ("el", "2 αβοκάντο ώριμα", "avocado", "2"),
        ("en", "3 garlic cloves, smashed", "garlic", "3"),
        ("en", "2 tbsp corn starch", "cornstarch", "2 tbsp"),
        ("en", "2 cups chicken or vegetable broth", "chicken_broth", "2 cups"),
        ("en", "2 cups water for the rice", "water", "2 cups"),
        ("en", "2 cups hazelnuts, toasted", "hazelnuts", "2 cups"),
        ("en", "1 cup butter/margarine", "butter", "1 cup"),
        ("en", "½ a lemon zested and juiced", "lemon", "½ a"),
        ("en", "0.5 cup crumbled feta cheese", "feta", "0.5 cup crumbled"),
        ("en", "1 1/2 cups/190 grams flour (see tip)", "flour", "1 1/2 cups/190 grams"),
        ("es", "2 cebollas dulces", "onion", "2"),
        ("es", "200 ml de nata agria", "creme_fraiche", "200 ml"),
        ("fr", "6 c.à.s d'huile d'olive", "olive_oil", "6 c.à.s"),
        ("hr", "1 žlica maslinovog ulja", "olive_oil", "1 žlica"),
        ("hu", "3 dl Tej", "milk", "3 dl"),
        ("it", "150 ml Panna fresca liquida", "cream", "150 ml"),
        ("ko", "월계수잎 3장", "bay_leaf", "3장"),
        ("lv", "100 g svaigs čili pipars", "fresh_chili_pepper", "100 g"),
        ("nl", "1 teentje knoflook", "garlic", "1"),
        ("pl", "ziemniaki 1 kilogram", "potatoes", "1 kilogram"),
        ("pt_BR", "1 colher (chá) de sal", "salt", "1 colher (chá)"),
        ("pt_BR", "2 c. de chá sal", "salt", "2 c. de chá"),
        ("ru", "лимон - 1 шт (цедра и сок)", "lemon", "1 шт"),
        ("sl", "1 zavitek pecilnega praška", "baking_powder", "1 zavitek"),
        ("sv", "1 msk olivolja", "olive_oil", "1 msk"),
        ("zh_Hans", "150克 鸡胸肉", "chicken_breast", "150克"),
        ("zh_Hans", "一勺 盐", "salt", "一勺"),
        ("zh_Hans", "50克 白巧克力", "white_chocolate", "50克"),
    ],
)
def test_match_in_household_language(
    get_household: GetHousehold,
    language: str,
    line: str,
    key: str,
    description: str,
):
    assert match(get_household(language), line) == [[(key, description)]]


@pytest.mark.parametrize(
    "lines",
    [
        ["2 cups flour", "1 tsp salt", "3 eggs"],
        ["500 g de farine", "1 pincée de sel", "3 œufs"],
        ["3 łyżki mąki", "1 szczypta soli", "3 jajka"],
        ["мука - 500 г", "соль - по вкусу", "яйца - 3 шт."],
    ],
)
def test_match_in_foreign_language(get_household: GetHousehold, lines: list[str]):
    household = get_household("de")
    names = [m[0].name for m in ItemMatcher(household, lines).match_lines(lines)]
    assert names == ["Mehl", "Salz", "Eier"]


@pytest.mark.parametrize(
    "language,line",
    [
        ("de", "Salz und Pfeffer"),
        ("en", "Salt and freshly ground black pepper"),
        ("en", "1 tsp salt and pepper"),
        ("fr", "Sel, poivre du moulin"),
        ("nl", "snuf peper en zout"),
        ("ru", "соль, черный перец - по вкусу"),
    ],
)
def test_match_more_than_one_ingredient(
    get_household: GetHousehold, language: str, line: str
):
    [matches] = match(get_household(language), line)
    assert {key for key, _ in matches} == {"salt", "pepper"}


@pytest.mark.parametrize("language", sorted(SUPPORTED_LANGUAGES))
def test_default_items_are_found_in_every_language(
    get_household: GetHousehold, language: str
):
    names = list(_default_items(language).items())
    if not names:
        pytest.skip("There are no translated default items")
    german = _default_items("de")
    lines = [f"200 g {name}" for _, name in names]
    matcher = ItemMatcher(get_household("de"), lines, language)
    found = sum(
        german[key] in {match.name for match in matches}
        for (key, _), matches in zip(names, matcher.match_lines(lines))
    )
    # a few default items have the same name in a language
    assert found / len(names) > 0.95


def test_match_prefers_the_first_alternative(get_household: GetHousehold):
    household = get_household("de")
    assert match(household, "3 EL Margarine oder Butter") == [[("margarine", "3 EL")]]


def test_match_renamed_item():
    household = import_household("de")
    item = Item.find_by_default_key(household.id, "flour")
    assert item
    item.name = "Dinkelmehl"
    item.save()
    assert match(household, "2 cups flour") == [[("flour", "2 cups")]]


@pytest.mark.parametrize("name", ["Räucher Paprika", "Räucher-Paprika"])
def test_match_own_item(name: str):
    household = import_household("de")
    item = Item.create_by_name(household.id, name)
    lines = ["1 TL Räucher Paprika", "1 TL Räucher-Paprika", "1 TL Räucherpaprika"]
    for [found] in ItemMatcher(household, []).match_lines(lines):
        assert (found.item, found.description) == (item, "1 TL")


def test_new_item_is_named_in_household_language():
    household = import_household("de")
    item = Item.find_by_default_key(household.id, "flour")
    assert item
    item.delete()
    [[found]] = ItemMatcher(household, []).match_lines(["2 cups flour"])
    assert (found.name, found.item) == ("Mehl", None)


def test_item_without_default_key():
    household = import_household("de")
    item = Item.find_by_default_key(household.id, "flour")
    assert item
    item.default_key = None
    item.save()
    [[found]] = ItemMatcher(household, []).match_lines(["2 cups flour"])
    assert found.item == item


@pytest.mark.parametrize(
    "language,line,name,description",
    [
        ("de", "1 Dose Pizzatomaten (400 g)", "Pizzatomaten", "1 Dose"),
        ("de", "n. B. Trüffel, gehobelt", "Trüffel", "n. B."),
        ("en", "2 pork chops, patted dry", "Pork chops", "2"),
        ("fr", "250 g de coquillettes", "Coquillettes", "250 g"),
        ("fr", "20 cl de lait d'amande", "Lait d'amande", "20 cl"),
        ("zh_Hans", "适量 五香粉", "五香粉", "适量"),
    ],
)
def test_name_of_unknown_ingredient(
    get_household: GetHousehold,
    language: str,
    line: str,
    name: str,
    description: str,
):
    [[found]] = ItemMatcher(get_household(language), [line]).match_lines([line])
    assert (found.name, found.description, found.item) == (name, description, None)


def test_unknown_ingredient(get_household: GetHousehold):
    lines = ["2 spsk sukker", "1 spsk fint lakridspulver (sødt)"]
    matcher = ItemMatcher(get_household("da"), lines)
    [_, [unknown]] = matcher.match_lines(lines)
    # spsk is a unit because of the first line
    assert (unknown.name, unknown.description) == ("Fint lakridspulver", "1 spsk")
    assert unknown.item is None


@pytest.mark.parametrize(
    "line",
    [
        "1 tsp unknown powder",  # powder is a cosmetic
        "1 cup almond milk",  # no milk
    ],
)
def test_similar_item_is_not_used(get_household: GetHousehold, line: str):
    [[(key, _)]] = match(get_household("en"), line)
    assert key is None


def test_name_is_no_prefix_search():
    household = import_household("de")
    item = Item.find_by_default_key(household.id, "rice")
    assert item
    item.delete()
    [[found]] = ItemMatcher(household, []).match_lines(["200 g Reis"])
    assert (found.name, found.item) == ("Reis", None)  # and not Reisessig


def test_heading_has_no_ingredient(get_household: GetHousehold):
    assert match(get_household("en"), "For the dough:", "") == [[], []]


def test_suggest(get_household: GetHousehold):
    matcher = ItemMatcher(get_household("de"), [])
    assert "Mehl" in matcher.suggest("100 g wholemeal flour")
    assert "Gemüsebrühe" in matcher.suggest("n. B. Gemüsebrühepulver")
    assert len(matcher.suggest("1 Zwiebel")) <= 6


@pytest.mark.parametrize(
    "code,language",
    [
        ("de", "de"),
        ("de-AT", "de"),
        ("de-CH", "de_CH"),
        ("pt-br", "pt_BR"),
        ("nb", "nb_NO"),
        ("no", "nb_NO"),
        ("zh-CN", "zh_Hans"),
        ("tlh", None),
        ("", None),
        (None, None),
    ],
)
def test_find_language(code: str | None, language: str | None):
    assert find_language(code) == language


def test_detect_language_of_inflected_words():
    assert detect_language(["500 g mąki", "2 łyżki oliwy", "szczypta soli"]) == "pl"


def test_match_name_with_help_of_an_llm():
    household = import_household("zh_Hans")
    own = Item.create_by_name(household.id, "烟熏甜椒粉")
    matcher = ItemMatcher(household, [])

    def key(name: str, english: str, selected: str = "") -> str | None:
        item = matcher.match_name(name, english, selected).item
        return item.default_key if item else None

    # both names mean potato, only the second one is a default item
    assert matcher.match_name("土豆").item is None
    assert key("土豆", "potato") == "potatoes"
    # the selected item is too general, almond milk no default item
    assert key("紫洋葱", "red onion", "洋葱") == "red_onions"
    assert key("杏仁奶", "almond milk", "牛奶") is None
    # varieties are the same product
    assert key("特级初榨橄榄油", "extra virgin olive oil") == "olive_oil"
    # the selected item and the name agree
    assert key("洋葱", "red onion", "洋葱") == "onion"
    # items the household created itself come first
    assert matcher.match_name("甜椒粉", "smoked paprika", own.name).item == own


def test_detect_language():
    assert detect_language(["500 g de farine", "2 oignons", "sel"]) == "fr"
    assert detect_language(["?"]) is None


def test_vocabulary_is_valid():
    with open(f"{TEMPLATES}/ingredients.json", encoding="utf-8") as f:
        vocabulary = json.load(f)
    with open(f"{TEMPLATES}/l10n/en.json", encoding="utf-8") as f:
        keys = set(json.load(f)["items"])
    assert set(vocabulary["not_edible"]) <= keys
    assert set(vocabulary["languages"]) <= set(SUPPORTED_LANGUAGES)
    for language, words in vocabulary["languages"].items():
        assert set(words) <= {"and", "or", "notes", "units", "varieties", "names"}, (
            language
        )
        unknown = {key for key in words.get("names", {}).values() if key} - keys
        assert not unknown, f"{language} has names for unknown default items"
