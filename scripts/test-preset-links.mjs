// Every preset of every recipe must be reachable the two ways a reader reaches
// it, without the builder silently landing somewhere else:
//
//   1. its link — the Presets tab's "Use this preset" href and the Markdown's
//      preset links (`presetLinkQuery`), which is also what the builder's own
//      address bar holds once the preset is picked (`variant=default` stays
//      implicit). A hardware's `meta.default_variant` once replaced the
//      preset's variant on such a link and dropped the preset.
//   2. a click from any node count — picking a preset of another strategy
//      moves the node count (`nodeCountForStrategyPick`); a single_node_*
//      preset picked at a saved 2-node count once left the page on
//      multi_node_* with the preset dropped.
//
// Reads the assembled content (`.content/<channel>`); no built `public/`.
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";
import yaml from "js-yaml";
import { getAllRecipes } from "../src/lib/recipes.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { presetPoints, resolvePointKey } from "../src/lib/recipe-presets.js";
import { nodeCountForStrategyPick } from "../src/lib/command-synthesis.js";
import { presetLinkQuery } from "../src/lib/selection-params.js";

const strategies = loadStrategies();
strategies.pd_cluster = yaml.load(fs.readFileSync(new URL("../strategies/pd_cluster.yaml", import.meta.url), "utf8"));
const taxonomy = loadTaxonomy();

// Every preset × point that a link can select. Presets whose hardware the
// taxonomy doesn't know, or pool launches that need a KV-offload pick to be
// selectable, are out of scope here (the pool suites cover the latter).
function* presetCases() {
  for (const recipe of getAllRecipes()) {
    for (const [key, preset] of Object.entries(recipe.presets || {})) {
      if (!taxonomy.hardware_profiles?.[preset.hardware]) continue;
      if (preset.pd_launch || preset.single_engine_pool) continue;
      const points = presetPoints(preset);
      for (const point of points.length ? points.map((p) => p.key) : [null]) yield { recipe, key, preset, point };
    }
  }
}

const describe = ({ recipe, key, point }, q) => `/${recipe.hf_id}?${q} (${key}${point ? `@${point}` : ""})`;

// What a link or click must land on: the preset (and point), its hardware,
// its strategy when it names one, one of its variants when it lists any.
function landingProblems(c, selection) {
  const { key, preset, point } = c;
  const problems = [];
  if (selection.hardware !== preset.hardware) problems.push(`hardware ${selection.hardware}`);
  if (selection.preset !== key) problems.push(`preset ${selection.preset}`);
  if (preset.strategy && selection.strategy !== preset.strategy) problems.push(`strategy ${selection.strategy}`);
  if (preset.variants?.length && !preset.variants.includes(selection.variant)) problems.push(`variant ${selection.variant}`);
  const wantPoint = presetPoints(preset).length ? resolvePointKey(preset, point) : null;
  if ((selection.point ?? null) !== wantPoint) problems.push(`point ${selection.point}`);
  const adjusted = (selection.adjusted || []).filter((a) => ["hardware", "variant", "strategy", "preset", "point"].includes(a.param));
  if (adjusted.length) problems.push(`adjusted ${adjusted.map((a) => `${a.param}=${a.requested}→${a.used}`).join(",")}`);
  return problems;
}

test("every preset's own link opens on that preset", () => {
  const failures = [];
  let checked = 0;
  for (const c of presetCases()) {
    const q = presetLinkQuery(c.key, c.preset, c.point);
    const { selection } = resolveSelection(c.recipe, new URLSearchParams(q), strategies, taxonomy);
    checked++;
    const problems = landingProblems(c, selection);
    if (problems.length) failures.push(`${describe(c, q)}: ${problems.join("; ")}`);
  }
  assert.ok(checked > 200, `only ${checked} preset links checked`);
  assert.deepEqual(failures, [], `${failures.length}/${checked} preset links land elsewhere:\n  ${failures.slice(0, 20).join("\n  ")}`);
});

test("picking a preset from any node count lands on its strategy", () => {
  const failures = [];
  let checked = 0;
  for (const c of presetCases()) {
    const { recipe, key, preset } = c;
    const deploy = strategies[preset.strategy]?.deploy_type;
    // PD pools size themselves; strategy-less presets follow the current one.
    if (deploy !== "single_node" && deploy !== "multi_node") continue;
    const hw = taxonomy.hardware_profiles[preset.hardware];
    if (deploy === "multi_node" && hw.scalable === false) continue;
    for (const from of [1, 2, 4]) {
      const nodes = nodeCountForStrategyPick(recipe, strategies, preset.strategy, from, hw.gpu_count || 8, preset.hardware);
      const q = new URLSearchParams(presetLinkQuery(key, preset, c.point));
      if (nodes !== 1) q.set("nodes", String(nodes));
      const { selection } = resolveSelection(recipe, q, strategies, taxonomy);
      checked++;
      const problems = landingProblems(c, selection);
      if (problems.length) failures.push(`from ${from} node(s) → ${nodes}: ${describe(c, q)}: ${problems.join("; ")}`);
    }
  }
  assert.ok(checked > 100, `only ${checked} preset picks checked`);
  assert.deepEqual(failures, [], `${failures.length}/${checked} preset picks land elsewhere:\n  ${failures.slice(0, 20).join("\n  ")}`);
});

test("nodeCountForStrategyPick moves to a count the strategy is offered at", () => {
  const recipe = { compatible_strategies: ["single_node_tp", "multi_node_tp", "multi_node_dep", "pd_cluster"], strategy_min_gpus: { multi_node_dep: 32 } };
  const pick = (s, from) => nodeCountForStrategyPick(recipe, strategies, s, from, 8, "h200");
  // Single-node drops to 1 from any count (the original bug: it stayed at 2).
  assert.equal(pick("single_node_tp", 2), 1);
  assert.equal(pick("single_node_tp", 1), 1);
  // Multi-node leaves 1 node and grows to its GPU floor, never shrinks.
  assert.equal(pick("multi_node_tp", 1), 2);
  assert.equal(pick("multi_node_tp", 4), 4);
  assert.equal(pick("multi_node_dep", 2), 4);
  // PD keeps the count (its pools size themselves).
  assert.equal(pick("pd_cluster", 2), 2);
});
