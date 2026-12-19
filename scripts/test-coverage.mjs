// Recipe coverage: a brand greyed only by variants' `supported_hardware`
// allowlists reads as "no recipe yet", never as "unsupported"; precision limits
// and `meta.hardware: unsupported` stay real limits. Checks the helper, the
// shared-link resolver's adjustment reason and the Markdown.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { contentDir } from "../src/lib/content-root.js";
import { CORE_RECIPES_URL, isUncoveredHardware, recipeCoverage } from "../src/lib/recipe-coverage.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";

const dir = contentDir();
const load = (f) => yaml.load(fs.readFileSync(f, "utf8"));
const taxonomy = load(path.join(dir, "taxonomy.yaml"));
const strategies = Object.fromEntries(
  ["strategies", "kv_store"].flatMap((d) => fs.readdirSync(path.join(dir, d))
    .filter((f) => f.endsWith(".yaml"))
    .map((f) => { const s = load(path.join(dir, d, f)); return [s.name, s]; })),
);
const hw = taxonomy.hardware_profiles;

const recipe = ({ hardware = {}, variants, source = { role: "core", repo: "vllm-project/vllm", edit_url: "https://example.test/edit" } } = {}) => ({
  hf_id: "org/model",
  meta: { title: "Model", tasks: ["text"], hardware },
  model: { model_id: "org/model", architecture: "dense", parameter_count: "1B", context_length: 4096 },
  variants: variants || { default: { precision: "bf16", vram_minimum_gb: 3 } },
  compatible_strategies: ["single_node_tp"],
  source,
});

test("no allowlist: no coverage note", () => {
  assert.equal(recipeCoverage(recipe(), taxonomy), null);
});

test("an allowlist leaving out whole brands: those brands are missing, not unsupported", () => {
  const r = recipe({ hardware: { xeon6: "verified" }, variants: { default: { precision: "bf16", vram_minimum_gb: 3, supported_hardware: ["xeon6"] } } });
  const c = recipeCoverage(r, taxonomy);
  assert.deepEqual(c.brands, ["Intel"]);
  assert.ok(c.missing_brands.includes("NVIDIA") && c.missing_brands.includes("AMD"));
  assert.equal(c.base_model, "org/model");
  assert.equal(c.contribute_url, "https://example.test/edit");
  assert.equal(isUncoveredHardware(r, hw.h200, "h200"), true);
});

test("an overlay-owned recipe points contributors at vllm's recipes, not its own file", () => {
  const r = recipe({
    hardware: { ascend_910c: "verified" },
    variants: { default: { precision: "bf16", vram_minimum_gb: 3, supported_hardware: ["ascend_910c"] } },
    source: { role: "overlay", repo: "vllm-project/vllm-ascend", edit_url: "https://example.test/ascend" },
  });
  const c = recipeCoverage(r, taxonomy);
  assert.deepEqual(c.brands, ["Huawei"]);
  assert.equal(c.owner, "vllm-project/vllm-ascend");
  assert.equal(c.contribute_url, CORE_RECIPES_URL);
});

test("precision limits and `unsupported` are real limits, not coverage gaps", () => {
  // NVFP4 runs on Blackwell only: AMD is blocked by precision, not an allowlist.
  const nvfp4 = recipe({ variants: { default: { precision: "nvfp4", vram_minimum_gb: 3 } } });
  assert.equal(recipeCoverage(nvfp4, taxonomy), null);
  assert.equal(isUncoveredHardware(nvfp4, hw.mi355x, "mi355x"), false);
  // Every NVIDIA profile marked unsupported: that's a confirmed blocker.
  const nvidiaIds = Object.keys(hw).filter((id) => hw[id].brand === "NVIDIA");
  const blocked = recipe({ hardware: Object.fromEntries(nvidiaIds.map((id) => [id, "unsupported"])) });
  assert.equal(isUncoveredHardware(blocked, hw.h200, "h200"), false);
  assert.ok(!recipeCoverage(blocked, taxonomy)?.missing_brands.includes("NVIDIA"));
});

test("a shared link asking for uncovered hardware says why it fell back, and the Markdown carries the note", () => {
  const r = recipe({ hardware: { ascend_910c: "verified" }, variants: { default: { precision: "bf16", vram_minimum_gb: 3, supported_hardware: ["ascend_910c"] } } });
  const query = new URLSearchParams("hardware=h200");
  const resolved = resolveSelection(r, query, strategies, taxonomy);
  const adj = resolved.selection.adjusted.find((a) => a.param === "hardware");
  assert.match(adj.reason, /not covered by this recipe: no variant lists it/);
  const urls = selectionUrls("https://recipes.example", r.hf_id, query, resolved.selection.hardware);
  const md = selectionMarkdown(r, resolved, { strategies, taxonomy, urls });
  assert.match(md, /\*\*Coverage:\*\* this recipe covers only Huawei hardware/);
  assert.match(md, /Base model: https:\/\/huggingface\.co\/org\/model/);
});
