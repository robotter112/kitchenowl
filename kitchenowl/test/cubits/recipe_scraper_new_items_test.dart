import 'package:flutter_test/flutter_test.dart';
import 'package:kitchenowl/cubits/recipe_scraper_cubit.dart';
import 'package:kitchenowl/models/item.dart';
import 'package:kitchenowl/models/recipe.dart';

void main() {
  test("Items without an id are counted once as new", () {
    const state = RecipeScraperLoadedState(
      recipe: Recipe(name: "Cake"),
      items: {
        "2 eggs": RecipeItem(id: 1, name: "Eggs"),
        "1 tsp sumac": RecipeItem(name: "Sumac"),
        "sumac to serve": RecipeItem(name: "sumac"),
        "For the dough:": null,
      },
    );

    expect(state.newItems, 1);
  });
}
