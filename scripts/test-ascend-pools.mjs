import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { matchingPoolPresets, poolPresetForSelection, validatePresets } from "../src/lib/recipe-presets.js";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const backend = "ascend_store_memcache";

function fixture() {
  const recipe = poolRecipe();
  const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", kv_offload: backend });
  return { recipe, query };
}

function buildApi(t, recipe) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-pool-api-"));
  t.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
  const root = path.resolve(import.meta.dirname, "..");
  const content = path.join(tmp, "content");
  const output = path.join(tmp, "public");
  const { hf_id, ...source } = recipe;
  const file = path.join(content, "models", hf_id + ".yaml");
  fs.mkdirSync(path.dirname(file), { recursive: true });
  for (const name of ["taxonomy.yaml", "platforms.yaml", "strategies", "kv_store"]) {
    fs.cpSync(path.join(root, name), path.join(content, name), { recursive: true });
  }
  fs.writeFileSync(file, yaml.dump(source, { noRefs: true }));
  const run = spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], { cwd: root, encoding: "utf8",
    env: { ...process.env, RECIPES_CONTENT_DIR: content, RECIPES_PUBLIC_DIR: output } });
  assert.ifError(run.error);
  return { run, output };
}

test("the static API build rejects Ascend mount conflicts in recommended and alternative PD commands without presets", (t) => {
  for (const [compatible, overrides, conflict] of [
    [["pd_cluster"], { docker_volumes: ["/root/.cache/huggingface"] }, /conflicting mounts.*model cache/],
    [["single_node_tp", "pd_cluster"], { docker_volumes: ["/var/log/npu"], docker_pd_volumes: ["/usr/slog"] }, /conflicting .*mounts for \/usr\/slog/i],
  ]) {
    const recipe = poolRecipe();
    delete recipe.presets;
    recipe.compatible_strategies = compatible;
    recipe.variants.default.hardware_overrides = { ascend_950dt: overrides };
    const { run } = buildApi(t, recipe);
    assert.equal(run.status, 1, run.stderr + run.stdout);
    assert.match(run.stderr, /test\/Ascend-PD.*default.*ascend_950dt.*pd_cluster/);
    assert.match(run.stderr, conflict);
    assert.doesNotMatch(run.stderr, /command synthesis failed/);
  }
});

test("unavailable PD layouts still warn outside strict preset builds", (t) => {
  const recipe = poolRecipe();
  const preset = recipe.presets.pd;
  preset.roles.decode.processes[0].devices = preset.roles.prefill.processes[0].devices;
  const render = (strict) => renderCommand(recipe, "default", "pd_cluster", preset.hardware, 1, [], strategies, taxonomy,
    null, backend, "pd", null, strict);
  const warn = t.mock.method(console, "warn", () => {});
  assert.equal(render(false), null);
  assert.match(warn.mock.calls[0].arguments[0], /command synthesis failed.*decode.*conflicts with prefill/);
  assert.throws(() => render(true), /Invalid preset pd.*decode.*conflicts with prefill/);
});

test("normal static API build publishes the same PD and single-engine launches as the page", (t) => {
  const { recipe, query } = fixture();
  const { run, output } = buildApi(t, recipe);
  assert.equal(run.status, 0, run.stderr + run.stdout);
  const published = (preset) => JSON.parse(fs.readFileSync(path.join(output, recipe.hf_id, "presets", preset + ".json"), "utf8"));

  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const { selection, rendering } = resolved;
  assert.equal(selection.preset, "pd");
  assert.equal(rendering.node_count, 1);
  assert.equal(rendering.router.port, 9000);
  const point = published("pd").points.default;
  for (const role of ["prefill", "decode"]) assert.deepEqual(point[role].node_commands, rendering[role].node_commands);
  assert.deepEqual(point.router.argv, rendering.router.argv);
  assert.deepEqual(point.pd_launch, rendering.pd_launch);
  const page = "https://recipes.vllm.ai/" + recipe.hf_id;
  const md = selectionMarkdown(recipe, resolved, { taxonomy, strategies, urls: { page, json: page + ".json" } });
  assert.ok(md.includes(`[Pool setup guide](<${rendering.pd_launch.setup_url}>)`));
  const serve = md.split("## Serve\n")[1].split("\n## ")[0];
  const commands = Array.from(serve.matchAll(/^```bash\n([\s\S]+?)\n```$/gm), (match) => match[1]);
  assert.deepEqual(commands, [rendering.prefill.node_commands[0].processes[0].command,
    rendering.decode.node_commands[0].processes[0].command, rendering.router.command]);
  assert.equal(serve.split("Started DP Coordinator process").length - 1, 1);
  assert.doesNotMatch(serve, /^### (?:Preflight|Stage|All \d+ processes)/m);
  query.set("preset", "pd");
  query.delete("strategy");
  query.delete("kv_offload");
  assert.deepEqual(resolveSelection(recipe, query, strategies, taxonomy).rendering.router.argv, point.router.argv);
  query.set("kv_offload", "off");
  assert.ok(!resolveSelection(recipe, query, strategies, taxonomy).rendering?.pd_launch);

  for (const key of ["mooncake", "memcache", "layerwise"]) {
    const preset = recipe.presets[key], artifact = published(key);
    for (const [name, point] of Object.entries(artifact.points)) {
      const params = new URLSearchParams({ preset: key, hardware: preset.hardware, variant: preset.variants[0], point: name });
      const actual = resolveSelection(recipe, params, strategies, taxonomy);
      assert.equal(actual.selection.preset, key);
      assert.equal(point.single_engine_pool.backend, preset.select.kv_offload);
      assert.deepEqual(point.argv, actual.rendering.argv);
      assert.deepEqual(point.single_engine_pool, actual.rendering.single_engine_pool);
    }
  }
  assert.equal(published("mooncake").default_point, "dram");
  assert.deepEqual(Object.keys(published("mooncake").points).sort(), ["dram", "ssd"]);
});

test("a backend unavailable on a model is reported and cannot activate a launch", () => {
  const { recipe, query } = fixture();
  query.set("kv_offload", "ascend_store_mooncake");
  const { selection, rendering } = resolveSelection(recipe, query, strategies, taxonomy);
  assert.ok(!rendering?.pd_launch);
  assert.ok(selection.adjusted.some((a) => a.param === "kv_offload"));
});

test("the PD strategy offers only the pool backends enabled for this model", () => {
  const recipe = poolRecipe();
  const memcache = recipe.presets.pd;
  const mooncake = "ascend_store_mooncake";
  recipe.presets.pd_mooncake = { ...memcache, select: { ...memcache.select, kv_offload: mooncake } };
  const scope = [recipe, memcache.hardware, memcache.strategy, "default"];
  const choices = () => matchingPoolPresets(...scope).map((preset) => preset.key);
  assert.deepEqual(choices(), ["pd", "pd_mooncake"]);
  assert.equal(poolPresetForSelection(...scope), null);

  recipe.kv_offload_support = { [backend]: "unsupported" };
  assert.deepEqual(choices(), ["pd_mooncake"]);
  assert.equal(poolPresetForSelection(...scope), "pd_mooncake");
  assert.equal(poolPresetForSelection(...scope, backend, "pd"), null);
  recipe.kv_offload_support[mooncake] = "unsupported";
  assert.deepEqual(choices(), []);
});

test("missing pool selectors report preset and point validation errors together", () => {
  for (const key of ["mooncake", "pd"]) {
    const recipe = poolRecipe();
    const preset = recipe.presets[key];
    delete preset.select;
    preset.points = { inherited: { label: "Inherited", remove_args: ["invalid-flag"] } };
    const errors = validatePresets(recipe, taxonomy, recipe.compatible_strategies, [], strategies.pd_cluster.connectors);
    assert.ok(errors.some((message) => message.startsWith(`presets.${key}:`) && message.includes("backend")), errors);
    assert.ok(errors.some((message) => message.startsWith(`presets.${key}.points.inherited.remove_args:`)), errors);
  }
});

test("pool point and decode conflicts identify their deployment for the builder", () => {
  const recipe = poolRecipe();
  const render = (key, point, dcp) => {
    const preset = recipe.presets[key];
    return resolveCommand(recipe, "default", preset.strategy, preset.hardware, [], strategies, taxonomy,
      [], 1, null, {}, preset.select.kv_offload, null, "python", preset.select.pd_router, "http",
      dcp, key, point, preset.select.pd_connector);
  };
  for (const [key, otherBackend, layout] of [
    ["mooncake", "ascend_store_memcache", "single_engine_pool"],
    ["pd", "ascend_store_mooncake", "pd_launch"],
  ]) {
    recipe.presets[key].points = { conflicting: { label: "Conflicting", select: { kv_offload: otherBackend } } };
    assert.throws(() => render(key, "conflicting", null), {
      name: "RangeError", message: `${layout}: a pool point must keep its preset backend`,
    });
  }
  delete recipe.presets.pd.points;
  assert.throws(() => render("pd", null, 32), {
    name: "RangeError", message: "pd_launch: DCP conflicts with the fixed decode role",
  });
});

test("invalid layouts cannot publish a preset", () => {
  const { recipe } = fixture();
  const key = "pd";
  for (const mutate of [
    (p) => { p.shared_node = true; },
    (p) => { p.roles.decode.devices = [...p.roles.decode.processes[0].devices]; },
    (p) => { p.points = { shared: { label: "Shared host", shared_node: true } }; },
    (p) => { p.roles.decode.processes[0].devices = p.roles.prefill.processes[0].devices; },
    (p) => { p.roles.decode.processes[0].http_port = p.router_port; },
    (p) => { p.roles.decode.processes[0].lookup_id = p.roles.prefill.processes[0].lookup_id; },
    (p) => { p.roles.decode.processes[0].dp_start = 7; },
    (p) => { p.pd_launch.stages[0].start = ["absent"]; },
    (p) => { p.select.pd_router = "dynamo"; },
  ]) {
    const p = structuredClone(recipe.presets[key]);
    mutate(p);
    const errors = validatePresets({ ...recipe, presets: { [key]: p } }, taxonomy, ["pd_cluster"], [], strategies.pd_cluster.connectors);
    assert.ok(errors.some((e) => e.includes(key)), JSON.stringify(p.pd_launch));
  }
});

test("independent service declarations cannot be interpreted as pooled worker processes", () => {
  for (const mutate of [
    (p) => {
      p.roles.prefill.instances = p.roles.prefill.processes;
      delete p.roles.prefill.processes;
    },
    (p) => { p.roles.prefill.instances = [{ engine_id: "second" }]; },
    (p) => { p.points = { dual: { label: "Two Prefills", roles: { prefill: { instances: [{ engine_id: "second" }] } } } }; },
  ]) {
    const { recipe } = fixture();
    const preset = recipe.presets.pd;
    mutate(preset);
    const point = preset.points?.dual ? "dual" : undefined;
    assert.throws(() => renderCommand(recipe, "default", "pd_cluster", preset.hardware, 1, [], strategies, taxonomy,
      null, backend, "pd", point, true), /instances|processes/);
    const errors = validatePresets(recipe, taxonomy, recipe.compatible_strategies, [], strategies.pd_cluster.connectors);
    assert.match(errors.join("\n"), /instances|processes/);
  }
});

test("shared-host Memcache startup checks both files before executing any worker", () => {
  const { recipe, query } = fixture();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pool with space-"));
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  try {
    // Use the real local Python through a POSIX shim where Windows calls it python.
    if (process.platform === "win32") fs.writeFileSync(path.join(tmp,"python3"), '#!/bin/sh\nexec python "$@"\n');
    const { rendering } = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs: { MEMCACHE_CONFIG_DIR: tmp.replaceAll("\\","/") } });
    const [check] = rendering.pd_launch.preflight;
    assert.equal(check.paths.length, 2);
    const env = { ...process.env, PATH: tmp + path.delimiter + process.env.PATH };
    const run = () => spawnSync(bash, check.argv.slice(1), { env, encoding: "utf8", timeout: 10000 });
    const [p,d] = check.paths;
    const safe = "ubsio.standalone.force_new_disk = false\n";
    fs.writeFileSync(p,safe);
    for (const config of [null, "# missing\n", safe.replace("false","true"), safe.replace("false","unknown"), safe+safe, safe]) {
      if (config === null) fs.rmSync(d,{force:true}); else fs.writeFileSync(d,config);
      const result = run();
      assert.ifError(result.error);
      if (config === safe) assert.equal(result.status, 0, result.stderr);
      else { assert.notEqual(result.status, 0); assert.match(result.stderr, /mmc-local-d\.conf/); }
      assert.equal(fs.readFileSync(p,"utf8"), safe);
      if (config !== null) assert.equal(fs.readFileSync(d,"utf8"), config);
    }
    for (const role of ["prefill","decode"]) assert.ok(rendering[role].command.includes("mmc-local-p.conf") && rendering[role].command.includes("mmc-local-d.conf"));
  } finally {
    fs.rmSync(tmp,{recursive:true,force:true});
  }
});

test("explicit KV Offload links discard a mismatched pool preset before applying its defaults", () => {
  const recipe = poolRecipe();
  for (const key of ["pd", "mooncake"]) {
    const preset = recipe.presets[key];
    preset.select.features = { spec_decoding: false };
    const query = new URLSearchParams({ hardware: preset.hardware, strategy: preset.strategy, preset: key });
    if (preset.pd_launch) {
      query.set("pd_router", "smg");
      query.set("pd_connector", "nixl");
      query.set("dcp", "4");
    }
    const resolve = () => resolveSelection(recipe, query, strategies, taxonomy);
    const active = resolve();
    assert.equal(active.selection.kv_offload, preset.select.kv_offload);
    assert.deepEqual(active.selection.features, []);
    query.set("kv_offload", preset.select.kv_offload);
    assert.deepEqual(resolve().rendering, active.rendering);

    query.set("preset", "baseline");
    query.set("kv_offload", "off");
    const baseline = resolve();
    assert.ok(baseline.selection.features.includes("spec_decoding"));
    if (preset.pd_launch) assert.equal(baseline.rendering.pd_router, "smg");
    query.set("preset", key);
    for (const backend of ["", "off", "unknown", "ascend_store_" + (key === "pd" ? "mooncake" : "memcache")]) {
      query.set("kv_offload", backend);
      const { selection, rendering } = resolve();
      assert.equal(selection.preset, null);
      assert.equal(selection.kv_offload, null);
      assert.deepEqual(selection.features, baseline.selection.features);
      assert.deepEqual(selection.pd, baseline.selection.pd);
      assert.deepEqual(rendering, baseline.rendering);
    }

    const linked = { linked: new Set(["kv_offload", "pd_router", "pd_connector", "dcp"]),
      pdRouter: "smg", pdConnector: "nixl", dcp: 4 };
    const direct = (pick) => renderCommand(recipe, "default", preset.strategy, preset.hardware, 1, ["spec_decoding"],
      strategies, taxonomy, baseline.selection.pd, null, pick, undefined, false, linked);
    assert.deepEqual(direct(key), direct("baseline"));
  }
});
