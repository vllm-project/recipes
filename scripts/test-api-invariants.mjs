// Invariants every published JSON file must hold, checked against the built
// API rather than against a rendering this file constructs. The point is to
// catch a build that writes self-contradictory output: a command serving a
// checkpoint the recipe excludes from that hardware, a preset whose declared
// `variant` disagrees with the checkpoint in its own command, a TP wider than
// the node can hold.
//
// `test:render` compares resolveSelection() against these files, which catches
// a *disagreement* between the two paths. This file checks each file on its
// own terms, so it fails even when both paths are wrong in the same way.
//
// Run after `node scripts/build-recipes-api.mjs` (reads public/).

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { checkpointVariantKey, getAllRecipes } from "../src/lib/recipes.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { variantRunsOnHardware } from "../src/lib/command-synthesis.js";

const PUBLIC = process.env.RECIPES_PUBLIC_DIR ? path.resolve(process.env.RECIPES_PUBLIC_DIR) : path.join(process.cwd(), "public");
const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const profiles = taxonomy.hardware_profiles || {};

const recipes = getAllRecipes();

function jsonFiles(dir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) jsonFiles(full, out);
    else if (entry.name.endsWith(".json")) out.push(full);
  }
  return out;
}

const readJson = (file) => JSON.parse(fs.readFileSync(file, "utf8"));

// Every rendering a recipe publishes: the per-hardware files, their strategy
// alternatives, and each preset's points. Omni recipes carry a different shape
// (`{ command }`, no argv) and are covered by their own checks.
function* publishedRenderings(recipe) {
  for (const file of jsonFiles(path.join(PUBLIC, recipe.hf_id))) {
    const doc = readJson(file);
    const rel = path.relative(PUBLIC, file);
    if (doc?.points) {
      for (const [point, rendering] of Object.entries(doc.points)) {
        yield { rel: `${rel}#${point}`, rendering, preset: doc };
      }
    } else if (doc?.argv || doc?.head_argv || doc?.prefill?.argv || doc?.vllm_argv) {
      yield { rel, rendering: doc, preset: null };
    }
  }
}

const flagValue = (argv, flag) => {
  const at = argv.indexOf(flag);
  return at >= 0 ? argv[at + 1] : undefined;
};

// The argv a rendering launches with: `argv` for a single-node deployment,
// `head_argv` for multi-node, the prefill pool's for a PD cluster (both pools
// serve the same checkpoint, so either answers the question), or a Mooncake
// deployment's vLLM engine.
function launchArgv(rendering) {
  return rendering.argv || rendering.head_argv || rendering.prefill?.argv || rendering.vllm_argv || [];
}

// Every command a multi-node rendering launches: the head plus each follower
// rank. Rank-dependent flags (`--data-parallel-start-rank`, `--node-rank`)
// live only on the workers, so a check reading `head_argv` alone cannot see
// them.
function launchArgvs(rendering) {
  const workers = rendering.worker_argvs?.length
    ? rendering.worker_argvs
    : rendering.worker_argv ? [rendering.worker_argv] : [];
  return [
    { role: "head", argv: launchArgv(rendering) },
    ...workers.map((argv, i) => ({ role: `worker ${i + 1}`, argv })),
  ].filter(({ argv }) => argv?.length);
}

// The checkpoint a rendering serves. `vllm serve <id>` and Dynamo's
// `python -m dynamo.vllm --model <id>` are the two launch forms published here.
function servedCheckpoint(rendering) {
  const argv = launchArgv(rendering);
  const afterServe = argv[argv.indexOf("serve") + 1];
  if (argv.includes("serve") && afterServe) return afterServe;
  return flagValue(argv, "--model");
}

test("every published rendering runs the variant it declares, on the hardware it declares", () => {
  const wrong = [];
  let checked = 0;
  for (const recipe of recipes) {
    for (const { rel, rendering } of publishedRenderings(recipe)) {
      const { hardware, variant } = rendering;
      const profile = profiles[hardware];
      if (!profile) continue;
      const cfg = recipe.variants?.[variant];
      checked++;
      // A published file naming a variant the recipe doesn't define is worse
      // than one naming an incompatible variant: there is no checkpoint, no
      // vram budget and no precision to check it against. Don't fall back to
      // the `default` config — that would test a variant nobody published.
      if (!cfg) wrong.push(`${rel}: declares variant "${variant}", which ${recipe.hf_id} does not define`);
      else if (recipe.meta?.supported_variants?.[hardware] && !recipe.meta.supported_variants[hardware].includes(variant)) {
        wrong.push(`${rel}: variant "${variant}" excluded by meta.supported_variants.${hardware}`);
      } else if (!variantRunsOnHardware(profile, cfg, hardware)) {
        wrong.push(`${rel}: variant "${variant}" does not run on ${hardware} by the recipe's own rules`);
      }
    }
  }
  assert.ok(checked > 500, `only ${checked} renderings checked`);
  assert.deepEqual(wrong, [], `${wrong.length}/${checked} renderings contradict their recipe:\n  ${wrong.slice(0, 15).join("\n  ")}`);
});

function checkpointBuild(t) {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-supported-variants-"));
  t.after(() => fs.rmSync(temp, { recursive: true, force: true }));
  const root = path.resolve(import.meta.dirname, "..");
  const input = path.join(temp, "input");
  const output = path.join(temp, "public");
  fs.mkdirSync(path.join(input, "models/example"), { recursive: true });
  for (const name of ["taxonomy.yaml", "strategies", "kv_store"]) {
    fs.cpSync(path.join(root, name), path.join(input, name), { recursive: true });
  }
  const recipe = yaml.load(fs.readFileSync(path.join(root, "templates/recipe.yaml"), "utf8"));
  recipe.model.model_id = "example/Family";
  recipe.meta.default_hardware = "h200";
  recipe.meta.default_variant = { h100: "default" };
  const variant = (name, ...ids) => ({
    model_id: `example/${name}`, precision: "bf16", vram_minimum_gb: 10, supported_hardware: ids,
  });
  recipe.variants = {
    default: variant("Base", "h100", "h200", "b200"),
    small: variant("Small", "h200", "b200"),
    other: variant("Small", "h100"),
    future: variant("Future", "h100"),
  };
  recipe.presets = {
    tuned: { label: "Tuned", hardware: "h200", args: ["--enforce-eager"] },
    base: { label: "Base", hardware: "h100", variants: ["default"], args: ["--enforce-eager"] },
  };
  const build = (source = recipe, error) => {
    fs.writeFileSync(path.join(input, "models/example/Family.yaml"), yaml.dump(source));
    const run = spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], {
      cwd: root, encoding: "utf8",
      env: { ...process.env, RECIPES_CONTENT_DIR: input, RECIPES_PUBLIC_DIR: output },
    });
    assert.ifError(run.error);
    if (error) {
      assert.notEqual(run.status, 0, String(error));
      assert.match(run.stderr, error);
    } else assert.equal(run.status, 0, run.stderr);
  };
  const read = (name) => readJson(path.join(output, name));
  const exists = (name) => fs.existsSync(path.join(output, name));
  return { recipe, build, read, exists };
}

test("hardware lists reject invalid references, defaults, constraints and presets at build time", (t) => {
  const { recipe, build } = checkpointBuild(t);
  recipe.meta.supported_variants = { h200: ["small"] };
  for (const [mutate, error] of [
    [(r) => { r.meta.supported_variants.h200 = ["typo"]; }, /supported_variants\.h200: Unknown variant "typo"/],
    [(r) => { r.meta.hardware.h200 = "unsupported"; }, /supported_variants\.h200: .*unavailable/],
    [(r) => { r.meta.supported_variants.h200 = ["other"]; }, /supported_variants\.h200: .*incompatible/],
    [(r) => { r.variants.small.precision = "nvfp4"; }, /supported_variants\.h200: .*incompatible/],
    [(r) => { r.meta.supported_variants.h200.push("default"); }, /supported_variants\.h200: .*require a meta\.default_variant/],
    [(r) => { r.meta.default_variant.h200 = "default"; }, /supported_variants\.h200: .*not listed/],
    [(r) => { r.meta.default_variant.hopper = "default"; }, /supported_variants\.h200: .*not listed/],
    [(r) => { r.presets.tuned.variants = ["small", "default"]; }, /presets\.tuned\.variants: .*excluded by meta\.supported_variants\.h200/],
    [(r) => {
      r.strategy_hardware = Object.fromEntries(r.compatible_strategies.map((s) => [s, { h200: "unsupported" }]));
    }, /supported_variants\.h200: no renderable strategy/],
  ]) {
    const broken = structuredClone(recipe);
    mutate(broken);
    build(broken, error);
  }
});

test("listed hardware publishes only applicable preset strategies", (t) => {
  const { recipe, build, read, exists } = checkpointBuild(t);
  recipe.meta.supported_variants = { h200: ["small"] };
  recipe.compatible_strategies = ["single_node_tp", "multi_node_tp"];
  recipe.strategy_hardware = { single_node_tp: { h200: "unsupported" } };
  recipe.presets.single = { ...recipe.presets.tuned, strategy: "single_node_tp" };
  build();
  assert.equal(read("example/Family/presets/tuned.json").strategy, "multi_node_tp");
  assert.equal(read("example/Family.json").presets.single.json, undefined);
  assert.ok(!exists("example/Family/presets/single.json"));
});

test("hardware lists constrain static strategies, presets and promoted checkpoints", (t) => {
  const { recipe, build, read, exists } = checkpointBuild(t);
  build();
  assert.ok(exists("example/Future.json"));
  assert.ok(exists("example/Base/hw/h200.json"));
  recipe.meta.supported_variants = { h100: ["default", "other"], h200: ["small"], b200: ["default"] };
  build();

  const family = read("example/Family.json");
  assert.equal(family.recommended_command.hardware, "h200");
  assert.equal(family.recommended_command.variant, "small");
  assert.equal(read("example/Family/presets/tuned.json").points.default.variant, "small");
  assert.equal(family.variants.future.json, undefined);
  assert.ok(!exists("example/Future.json"));
  assert.ok(!exists("example/Future/hw/h100.json"));
  assert.ok(!read("models.json").some((m) => m.hf_id === "example/Future"));
  assert.ok(!exists("example/Base/hw/h200.json"));
  assert.ok(!exists("example/Small/hw/b200.json"));
  const small = read("example/Small.json");
  assert.equal(family.variants.small.json, "/example/Small.json");
  assert.equal(family.variants.other.json, family.variants.small.json);
  assert.deepEqual(small.meta.supported_variants, { h100: ["other"], h200: ["default"] });
  assert.deepEqual(small.variants.default.supported_hardware, ["h200", "b200"]);
  assert.deepEqual(small.variants.other.supported_hardware, ["h100"]);
  assert.equal(small.meta.hardware.b200, "unsupported");
  assert.equal(small.presets.base, undefined);
  assert.equal(read("example/Base.json").presets.tuned, undefined);
  assert.deepEqual(Object.keys(small.recommended_command.by_hardware).sort(), ["h100", "h200"]);
  const explicit = new URLSearchParams({ hardware: "h100", variant: "small" });
  const conflict = new URLSearchParams({ hardware: "h100", variant: "future" });
  assert.equal(checkpointVariantKey(recipe, "example/Small", conflict, profiles), null);
  assert.equal(resolveSelection(recipe, conflict, strategies, taxonomy, { checkpoint: "example/Small" }).error.code, "checkpoint_mismatch");
  assert.equal(checkpointVariantKey(recipe, "example/Small", explicit, profiles), "small");
  assert.equal(resolveSelection(recipe, explicit, strategies, taxonomy).error.code, "unsupported_variant");
  // "default" is a stable alias for "small". Omitting the parameter below
  // is the only way to auto-select "other" on H100.
  const alias = new URLSearchParams({ hardware: "h100", variant: "default" });
  assert.equal(checkpointVariantKey(recipe, "example/Small", alias, profiles), "small");
  for (const [id, key] of [["h100", "other"], ["h200", "small"]]) {
    const query = new URLSearchParams({ hardware: id });
    assert.equal(checkpointVariantKey(recipe, "example/Small", query, profiles), key);
    const rec = read(small.recommended_command.by_hardware[id]);
    assert.ok(rec.alternatives.multi_node_tp);
    for (const rendering of [rec, ...Object.values(rec.alternatives).map(read)]) {
      assert.equal(rendering.variant, key);
      assert.equal(rendering.hardware, id);
      assert.equal(servedCheckpoint(rendering), "example/Small");
    }
  }
});

test("a shared checkpoint retains unlisted hardware defaults and per-variant metadata", (t) => {
  const { recipe, build, read } = checkpointBuild(t);
  recipe.meta.supported_variants = { h200: ["small", "other"] };
  recipe.meta.default_variant = { h200: "small", h100: "other" };
  recipe.model.default_frontend = "rust";
  Object.assign(recipe.variants.small, {
    supported_hardware: ["h100", "h200"], supported_features: ["tool_calling"],
    supported_frontends: ["python"], min_vllm_version: "0.34.0",
    install: { pip: { command: "uv pip install small" } }, base_args: ["--enforce-eager"],
  });
  recipe.variants.other.supported_hardware = ["h100", "h200"];
  recipe.variants.other.supported_features = ["reasoning"];
  recipe.features.tool_calling = {
    description: "Parser choices",
    default_mode: "base",
    modes: {
      base: { variants: ["default", "future"], args: [] },
      small: { variants: ["small"], args: ["--enable-auto-tool-choice"] },
    },
  };
  recipe.notes = [
    { when: { variants: ["small", "default"] }, body: "Small only" },
    { when: { variants: ["other"], features: ["reasoning"] }, body: "Other only" },
    { when: { variants: ["future"] }, body: "Unrelated" },
  ];
  recipe.troubleshooting = [{ title: "Other", body: "Fix", when: { variants: ["other"] } }];
  recipe.presets.tuned.variants = ["other"];
  build();

  const small = read("example/Small.json");
  assert.deepEqual(small.meta.default_variant, { h200: "default", h100: "other" });
  assert.deepEqual(small.meta.supported_variants, { h200: ["default", "other"] });
  assert.equal(read(small.recommended_command.by_hardware.h100).variant, "other");
  assert.equal(small.model.default_frontend, "rust");
  assert.equal(small.model.rust_frontend, undefined);
  assert.equal(small.model.min_vllm_version, recipe.model.min_vllm_version);
  assert.deepEqual(small.model.base_args, recipe.model.base_args);
  assert.deepEqual(small.model.install, read("example/Family.json").model.install);
  assert.deepEqual(small.variants.default.install, recipe.variants.small.install);
  assert.deepEqual(small.features.reasoning, recipe.features.reasoning);
  assert.deepEqual(small.features.tool_calling.modes.small.variants, ["default"]);
  assert.equal(small.features.tool_calling.modes.base, undefined);
  assert.equal(small.features.tool_calling.default_mode, undefined);
  assert.deepEqual(small.notes.map((n) => n.when.variants), [["default"], ["other"]]);
  assert.deepEqual(small.troubleshooting, recipe.troubleshooting);
  const query = new URLSearchParams({ hardware: "h200", preset: "tuned" });
  assert.equal(checkpointVariantKey(recipe, small.hf_id, query, profiles), "other");
  query.set("variant", "default");
  assert.equal(checkpointVariantKey(recipe, small.hf_id, query, profiles), "small");

  // Even a parent key named "default" can be excluded everywhere.
  recipe.variants.default.model_id = small.hf_id;
  recipe.variants.default.supported_hardware = ["h200"];
  delete recipe.presets.base;
  build();
  assert.equal(read("example/Small.json").meta.variant, "small");
  assert.equal(checkpointVariantKey(recipe, small.hf_id, query, profiles), "small");
});

test("configs sharing a checkpoint publish one endpoint without hardware lists", (t) => {
  const { recipe, build, read, exists } = checkpointBuild(t);
  recipe.model.default_frontend = "rust";
  Object.assign(recipe.variants.small, { supported_frontends: ["python"], min_vllm_version: "98.0.0" });
  Object.assign(recipe.variants.other, { supported_frontends: ["python"], min_vllm_version: "99.0.0" });
  build();
  const small = read("example/Small.json");
  assert.deepEqual(Object.keys(small.variants), ["default", "other"]);
  // Limits both configs have hold for the checkpoint.
  assert.equal(small.model.default_frontend, "python");
  assert.equal(small.model.rust_frontend, "unsupported");
  assert.equal(small.model.min_vllm_version, "98.0.0");
  assert.equal(small.recommended_command.hardware, "h200");
  assert.deepEqual(small.meta.default_variant, { h100: "other" });
  assert.equal(small.meta.supported_variants, undefined);
  assert.deepEqual(Object.keys(small.recommended_command.by_hardware).sort(), ["b200", "h100", "h200"]);
  for (const [id, key] of [["h200", "small"], ["b200", "small"], ["h100", "other"]]) {
    assert.ok(exists(`example/Small/hw/${id}.json`), id);
    assert.equal(read(`example/Small/hw/${id}.json`).variant, key);
    assert.equal(checkpointVariantKey(recipe, small.hf_id, new URLSearchParams({ hardware: id }), profiles), key);
  }
});

test("a shared checkpoint falls back to renderable hardware, or publishes nothing", (t) => {
  const { recipe, build, read, exists } = checkpointBuild(t);
  // The first config needs more H200 nodes than a PD pool may take.
  recipe.compatible_strategies = ["pd_cluster"];
  recipe.default_strategy = "pd_cluster";
  recipe.presets = {};
  Object.assign(recipe.variants.small, { vram_minimum_gb: 5000 });
  Object.assign(recipe.variants.other, { vram_minimum_gb: 2500, supported_hardware: ["h200", "b200"] });
  recipe.variants.small.supported_hardware = ["h200"];
  build();
  const small = read("example/Small.json");
  assert.equal(small.recommended_command.hardware, "b200");
  assert.equal(small.recommended_command.variant, "other");

  // Hardware the recipe marks unsupported leaves no config to publish.
  recipe.compatible_strategies = ["single_node_tp"];
  recipe.default_strategy = "single_node_tp";
  recipe.variants.small.vram_minimum_gb = recipe.variants.other.vram_minimum_gb = 10;
  recipe.variants.other.supported_hardware = ["h200"];
  recipe.meta.default_hardware = "b200";
  recipe.meta.hardware = { h200: "unsupported" };
  build();
  assert.equal(exists("example/Small.json"), false);
  assert.equal(exists("example/Small"), false);
  assert.ok(!JSON.stringify(read("models.json")).includes("example/Small"));
});

test("a published rendering serves the checkpoint its variant names", () => {
  const wrong = [];
  let checked = 0;
  for (const recipe of recipes) {
    for (const { rel, rendering } of publishedRenderings(recipe)) {
      const cfg = recipe.variants?.[rendering.variant];
      const expected = cfg?.model_id || recipe.model?.model_id;
      const served = servedCheckpoint(rendering);
      if (!expected || !served) continue;
      checked++;
      if (served !== expected) wrong.push(`${rel}: declares variant "${rendering.variant}" (${expected}) but serves ${served}`);
    }
  }
  assert.ok(checked > 500, `only ${checked} renderings checked`);
  assert.deepEqual(wrong, [], `${wrong.length}/${checked} serve a different checkpoint than they declare:\n  ${wrong.slice(0, 15).join("\n  ")}`);
});

// Legacy multi-node strategies derive their layout from the selected strategy.
// Explicit layouts can place multiple pipeline stages on one host.
const DIMENSION_BOUNDS = [
  // [flag, bound description, how many units the flag may span]
  ["--pipeline-parallel-size", "PP stages", (gpus, nodes) => nodes],
  ["--data-parallel-size", "DP ranks, at --data-parallel-size-local per node", (gpus, nodes, dpLocal) => nodes * (dpLocal || gpus)],
  ["--data-parallel-size-local", "DP ranks on one node", (gpus) => gpus],
  ["--tensor-parallel-size", "TP ranks across the cluster", (gpus, nodes) => gpus * nodes],
];

test("a multi-node rendering never asks for a parallel dimension its fabric cannot hold", () => {
  const wrong = [];
  const checked = new Set();
  for (const recipe of recipes) {
    for (const { rel, rendering } of publishedRenderings(recipe)) {
      if (rendering.deploy_type !== "multi_node") continue;
      const gpus = profiles[rendering.hardware]?.gpu_count;
      const nodes = rendering.node_count || 1;
      if (!gpus) continue;
      for (const { role, argv } of launchArgvs(rendering)) {
        const at = `${rel} (${role})`;
        const dpLocal = parseInt(flagValue(argv, "--data-parallel-size-local"), 10);
        if (rendering.instance_topology) {
          const layout = rendering.instance_topology;
          const axes = { dp: "data", pp: "pipeline", pcp: "prefill-context", tp: "tensor" };
          let world = 1;
          for (const [axis, name] of Object.entries(axes)) {
            const flag = `--${name}-parallel-size`;
            const size = Number(flagValue(argv, flag) ?? 1);
            assert.equal(size, layout[axis], `${at}: ${flag} disagrees with the published topology`);
            world *= size;
          }
          assert.equal(world / nodes, layout.devicesPerNodeUsed, at);
          assert.ok(world <= gpus * nodes, `${at}: ${world} ranks exceed the available devices`);
        }
        for (const [flag, what, bound] of DIMENSION_BOUNDS) {
          if (rendering.instance_topology && flag === "--pipeline-parallel-size") continue;
          const value = parseInt(flagValue(argv, flag), 10);
          // Absent or non-numeric: the strategy doesn't use this dimension here.
          if (!Number.isFinite(value)) continue;
          checked.add(flag);
          const limit = bound(gpus, nodes, Number.isFinite(dpLocal) ? dpLocal : null);
          if (value > limit) wrong.push(`${at}: ${flag} ${value} exceeds ${limit} (${what})`);
        }
        // --data-parallel-start-rank places a worker's first DP rank; one past
        // the last rank means it would run nothing.
        const startRank = parseInt(flagValue(argv, "--data-parallel-start-rank"), 10);
        const dp = parseInt(flagValue(argv, "--data-parallel-size"), 10);
        if (Number.isFinite(startRank) && Number.isFinite(dp)) {
          checked.add("--data-parallel-start-rank");
          if (startRank >= dp) wrong.push(`${at}: --data-parallel-start-rank ${startRank} is past the last of ${dp} DP ranks`);
        }
      }
    }
  }
  // Every dimension the catalog actually uses must have been exercised, or a
  // typo in a flag name above would silently pass.
  assert.ok(checked.has("--tensor-parallel-size") && checked.has("--data-parallel-size") && checked.has("--pipeline-parallel-size"),
    `dimensions not all exercised: saw ${[...checked].join(", ")}`);
  assert.deepEqual(wrong, [], `${wrong.length} over-subscribed dimensions:\n  ${wrong.slice(0, 15).join("\n  ")}`);
});

test("each preset file's declared variant matches the checkpoint in its own commands", () => {
  const wrong = [];
  let checked = 0;
  for (const recipe of recipes) {
    for (const { rel, rendering, preset } of publishedRenderings(recipe)) {
      if (!preset || !launchArgv(rendering).length) continue;
      const cfg = recipe.variants?.[rendering.variant];
      const expected = cfg?.model_id || recipe.model?.model_id;
      const served = servedCheckpoint(rendering);
      if (!expected || !served) continue;
      checked++;
      // The file's top-level `variant` is what a reader trusts; every point
      // below it must serve that same checkpoint.
      if (preset.variant !== rendering.variant) {
        wrong.push(`${rel}: file declares variant "${preset.variant}", point renders "${rendering.variant}"`);
      } else if (served !== expected) {
        wrong.push(`${rel}: declares variant "${rendering.variant}" (${expected}) but serves ${served}`);
      }
    }
  }
  assert.ok(checked > 100, `only ${checked} preset points checked`);
  assert.deepEqual(wrong, [], `${wrong.length}/${checked} preset points disagree with their file:\n  ${wrong.slice(0, 15).join("\n  ")}`);
});

test("a per-strategy file renders the deployment it names from the page query", () => {
  const wrong = [];
  let checked = 0;
  for (const recipe of recipes) {
    const base = path.join(PUBLIC, recipe.hf_id);
    if (!fs.existsSync(base)) continue;
    for (const file of jsonFiles(base)) {
      const match = path.relative(base, file).match(/^hw[/\\]([^/\\]+)[/\\]strategies[/\\](.+)\.json$/);
      if (!match) continue;
      const [, hardware, strategy] = match;
      const expected = readJson(file);
      if (!expected?.head_argv) continue;
      checked++;
      const query = new URLSearchParams({ hardware, strategy });
      if (expected.variant && expected.variant !== "default") query.set("variant", expected.variant);
      if (expected.node_count > 1) query.set("nodes", String(expected.node_count));
      const got = resolveSelection(recipe, query, strategies, taxonomy)?.rendering;
      if (!got) wrong.push(`${path.relative(PUBLIC, file)}: the page query renders nothing`);
      else if (got.deploy_type !== expected.deploy_type) {
        wrong.push(`${path.relative(PUBLIC, file)}: file says ${expected.deploy_type}, the query renders ${got.deploy_type}`);
      }
    }
  }
  assert.ok(checked > 500, `only ${checked} per-strategy files checked`);
  assert.deepEqual(wrong, [], `${wrong.length}/${checked} per-strategy files are unreachable or mis-typed:\n  ${wrong.slice(0, 15).join("\n  ")}`);
});
