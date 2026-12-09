// `meta.related_recipes` entries are either an `"<org>/<repo>"` HF id or the
// older slug. SCHEMA.md says the org half is lowercase, while the directory
// names keep the author's casing, so both must resolve case-insensitively.
// Before this, a lowercase entry silently rendered no Related row.
import assert from "node:assert/strict";
import { test } from "node:test";
import { getAllRecipes, resolveRecipeRef } from "../src/lib/recipes.js";

const recipes = getAllRecipes();

test("resolves an hf_id case-insensitively", () => {
  const sample = recipes.find((r) => /[A-Z]/.test(r.hf_org));
  assert.ok(sample, "expected at least one recipe whose org has uppercase letters");
  const ref = `${sample.hf_org.toLowerCase()}/${sample.hf_repo}`;
  assert.equal(resolveRecipeRef(recipes, ref)?.hf_id, sample.hf_id);
});

test("resolves a slug case-insensitively", () => {
  const sample = recipes.find((r) => r.meta?.slug);
  assert.ok(sample, "expected at least one recipe with a slug");
  const ref = String(sample.meta.slug).toUpperCase();
  assert.equal(resolveRecipeRef(recipes, ref)?.hf_id, sample.hf_id);
});

test("returns null for an entry that names no recipe", () => {
  assert.equal(resolveRecipeRef(recipes, "no-such-org/no-such-recipe"), null);
});

test("every published related_recipes entry resolves", () => {
  const missing = [];
  for (const recipe of recipes) {
    for (const ref of recipe.meta?.related_recipes || []) {
      if (!resolveRecipeRef(recipes, ref)) missing.push(`${recipe.hf_id} -> ${ref}`);
    }
  }
  assert.deepEqual(missing, []);
});
