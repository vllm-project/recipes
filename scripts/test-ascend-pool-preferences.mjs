import assert from "node:assert/strict";
import { test } from "node:test";
import { kvOffloadPreference, restorePoolPreference } from "../src/lib/preferences.js";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";
import { strategySelectionUpdate } from "../src/lib/recipe-presets.js";
import { changesPoolSelection } from "../src/lib/url-state.js";
import { applyBuilderQueryUpdates } from "../src/lib/selection-params.js";

const memcache = "ascend_store_memcache";
const hardware = "ascend_950dt";
const variant = "default";

test("a new pool selection is scoped to its preset and hardware, while ordinary controls retain it", () => {
  const query = new URLSearchParams({ hardware, variant, strategy: "pd_cluster", preset: "pd",
    kv_offload: memcache, point: "dram", pool_mode: "new" });
  const selected = Object.fromEntries(query);
  for (const change of [{ preset: "second" }, { preset: "" }, { point: "ssd" }, { hardware: "ascend_910b" },
    { strategy: "single_node_tp" }, { variant: "another" }, { kv_offload: "" }]) {
    assert.equal(changesPoolSelection(query, change, selected), true);
  }
  for (const change of [{ preset: "pd" }, { point: "dram" }, { hardware, variant }, { prefill_rank: 1 }, { frontend: "python" }]) {
    assert.equal(changesPoolSelection(query, change, selected), false);
  }
  const shortLink = new URLSearchParams({ preset: "pd", pool_mode: "new" });
  assert.equal(changesPoolSelection(shortLink, { kv_offload: memcache, strategy: "pd_cluster" }, selected), false);
  assert.equal(changesPoolSelection(shortLink, { hardware: "ascend_910b" }, selected), true);
});

test("a saved PD preset distinguishes two launches using the same backend", () => {
  const recipe = poolRecipe();
  recipe.presets.second = { ...recipe.presets.pd, label: "Second PD deployment" };
  const saved = kvOffloadPreference(recipe, memcache, "second");
  const restore = (query) => restorePoolPreference(recipe, hardware, variant, new URLSearchParams(query), saved);
  assert.deepEqual(saved, { kvOffload: memcache, poolPreset: "second", strategy: "pd_cluster" });
  assert.equal(restore(), "second");
  assert.equal(restore({ preset: "pd" }), "pd");
  for (const query of [{ preset: "baseline" }, { strategy: "single_node_tp" }, { kv_offload: "" }, { kv_offload: "off" }]) {
    assert.equal(restore(query), null);
  }
  assert.equal(restorePoolPreference(recipe, "ascend_910c", variant, new URLSearchParams(), saved), null);
  delete recipe.presets.second;
  assert.equal(restore(), null);
});

test("older backend-only preferences require a unique match and clearing removes both values", () => {
  const recipe = poolRecipe();
  const legacy = { kvOffload: memcache, strategy: "pd_cluster" };
  const query = new URLSearchParams();
  const restore = (saved) => restorePoolPreference(recipe, hardware, variant, query, saved);
  assert.equal(restore(legacy), "pd");
  recipe.presets.second = { ...recipe.presets.pd, label: "Second PD deployment" };
  assert.equal(restore(legacy), null);

  const selected = kvOffloadPreference(recipe, memcache, "second");
  // saveRecipeState merges partial updates and omits undefined fields.
  const switchTo = (backend) => JSON.parse(JSON.stringify({ ...selected, ...kvOffloadPreference(recipe, backend) }));
  assert.deepEqual(switchTo("simple"), { strategy: "pd_cluster", kvOffload: "simple" });
  assert.deepEqual(switchTo(""), { strategy: "pd_cluster" });
  assert.equal(restore(switchTo("")), null);
});

test("reselecting the active PD or single-engine strategy preserves the pool and point", () => {
  const recipe = poolRecipe();
  for (const strategy of ["pd_cluster", "single_node_tp"]) {
    assert.equal(strategySelectionUpdate(recipe, strategy, true, strategy, ""), null);
  }
  assert.deepEqual(strategySelectionUpdate(recipe, "pd_cluster", true, "single_node_tp", ""), {
    strategy: "single_node_tp", preset: "", point: "", kv_offload: "",
  });
  assert.deepEqual(strategySelectionUpdate(recipe, "pd_cluster", true, "pd_cluster", "pd"), {
    strategy: "pd_cluster", preset: "pd", point: "", kv_offload: memcache,
  });
});

test("leaving a pool-only PD strategy clears it from the share URL and the saved recipe", () => {
  const recipe = poolRecipe();
  const selected = kvOffloadPreference(recipe, memcache, "pd");
  const query = new URLSearchParams({ hardware, preset: "pd", strategy: "pd_cluster", kv_offload: memcache });
  const updates = { preset: "baseline", strategy: "", kv_offload: "" };
  assert.equal(applyBuilderQueryUpdates(query, updates, "single_node_tp", "pd_cluster"), true);
  assert.equal(query.toString(),
    new URLSearchParams({ hardware, preset: "baseline" }).toString());
  // Later unrelated writes on the same baseline must not reinsert the previous strategy.
  applyBuilderQueryUpdates(query, { frontend: "python" }, "single_node_tp", "pd_cluster");
  assert.equal(query.has("strategy"), false);
  // Undefined fields are removed by saveRecipeState on persistence.
  const saved = JSON.parse(JSON.stringify({ ...selected, ...kvOffloadPreference(recipe, "", null, true) }));
  assert.deepEqual(saved, {});
  assert.equal(restorePoolPreference(recipe, hardware, variant, new URLSearchParams(), saved), null);

  const supported = new URLSearchParams({ strategy: "pd_cluster", preset: "pd", kv_offload: memcache });
  applyBuilderQueryUpdates(supported, { preset: "baseline", kv_offload: "" }, "single_node_tp", "pd_cluster");
  assert.equal(supported.get("strategy"), "pd_cluster");
  assert.deepEqual(JSON.parse(JSON.stringify({ ...selected, ...kvOffloadPreference(recipe, "", null, false) })),
    { strategy: "pd_cluster" });
  // A named preset still pins the strategy even when it equals the recommendation.
  const linked = new URLSearchParams();
  applyBuilderQueryUpdates(linked, { preset: "pd", strategy: "pd_cluster" }, "pd_cluster", "single_node_tp");
  assert.equal(linked.get("strategy"), "pd_cluster");
});

test("switching from independent PD instances to a pool drops instance and rank selections", () => {
  const query = new URLSearchParams({ preset: "independent", prefill_instance: "1", prefill_rank: "1",
    decode_instance: "2", decode_rank: "1" });
  const updates = { preset: "pool", kv_offload: memcache };
  assert.equal(changesPoolSelection(query, updates, {}), true);
  assert.equal(applyBuilderQueryUpdates(query, updates, "pd_cluster", "pd_cluster"), true);
  assert.deepEqual(Object.fromEntries(query), { preset: "pool", strategy: "pd_cluster", kv_offload: memcache });
});
