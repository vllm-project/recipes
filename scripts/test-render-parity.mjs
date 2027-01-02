// The on-demand `.md` / `.json?<query>` routes resolve a page URL's query with
// resolveSelection; the static JSON API renders the same selections at build
// time. Every static per-hardware rendering (recommended + each strategy
// alternative) must come out identical when its selection is passed as a page
// query, or an agent reading `<page>.json?hardware=…` would get a different
// command than `/<hf_id>/hw/<hw>.json` for the same configuration.
//
// Run after `node scripts/build-recipes-api.mjs` (reads public/).

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { getAllRecipes } from "../src/lib/recipes.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { pickPdNodes, renderCommand, resolveSelection, synthesizeInstall } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { validateContextEntries } from "../src/lib/recipe-context.js";
import { presetSelect, resolvePresetKey } from "../src/lib/recipe-presets.js";
import { computeDockerMeta, effectiveCompatibleStrategies, isHardwareScalable, isStrategySupportedOnHardware, multiNodeFloor, needsMultiNode, pickLinkedVariant, isFrontendSupported, resolveFrontend, resolveOmniCommand, restoreVariantDefaults, variantRunsOnHardware, versionBelow } from "../src/lib/command-synthesis.js";
import { ascendPdPools, ascendPdRecipe, sharedAscendPdRecipe } from "./fixtures/ascend-pd.mjs";
import { placedAscendPdRecipe, placedDpAscendPdRecipe } from "./fixtures/pd-instance-placement.mjs";

const PUBLIC = process.env.RECIPES_PUBLIC_DIR ? path.resolve(process.env.RECIPES_PUBLIC_DIR) : path.join(process.cwd(), "public");
const strategies = loadStrategies();
strategies.pd_cluster = yaml.load(fs.readFileSync(new URL("../strategies/pd_cluster.yaml", import.meta.url), "utf8"));
const taxonomy = loadTaxonomy();
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(PUBLIC, rel), "utf8"));

test("Ascend PD URL overrides cannot bypass preset declarations or misreport the fallback", () => {
  for (const [name, edit, params, router = "vllm"] of [
    ["no declaration", (r) => { r.presets = {}; }, {}],
    ["Baseline", () => {}, { preset: "baseline" }],
    ["another variant", (r) => {
      r.variants.other = { ...r.variants.default };
      r.presets.ascend_pd.variants = ["default"];
    }, { variant: "other" }],
    ["unconfigured point", (r) => {
      delete r.presets.ascend_pd.select.pd_connector;
      r.presets.ascend_pd.points = {
        qualified: { default: true, select: { pd_connector: "mooncake_ascend" } },
        unconfigured: {},
      };
    }, { point: "unconfigured" }, "ascend"],
  ]) {
    const recipe = ascendPdRecipe();
    edit(recipe);
    const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd",
      features: "none", pd_router: "ascend", pd_connector: "mooncake_ascend", ...params });
    const resolved = resolveSelection(recipe, query, strategies, taxonomy);
    assert.equal(resolved.rendering.pd_router, router, name);
    assert.equal(resolved.rendering.pd_connector, "nixl", name);
    assert.equal(resolved.selection.pd_router, router, name);
    for (const [param, requested, used] of [["pd_router", "ascend", router], ["pd_connector", "mooncake_ascend", "nixl"]]) {
      assert.equal(resolved.selection.adjusted.some((a) => a.param === param && a.requested === requested && a.used === used), requested !== used, `${name}: ${param}`);
    }
  }
  const routerOnly = ascendPdRecipe();
  delete routerOnly.presets.ascend_pd.select.pd_connector;
  assert.equal(renderCommand(routerOnly, "default", "pd_cluster", "ascend_950dt", 1, [], strategies, taxonomy,
    ascendPdPools(), null, "ascend_pd", undefined, true).pd_router, "ascend");
  const connectorOnly = ascendPdRecipe();
  delete connectorOnly.presets.ascend_pd.select.pd_router;
  assert.throws(() => renderCommand(connectorOnly, "default", "pd_cluster", "ascend_950dt", 1, [], strategies, taxonomy,
    ascendPdPools(), null, "ascend_pd", undefined, true), /Invalid preset .*ascend_pd/);
  const invalidTransfer = ascendPdRecipe();
  invalidTransfer.presets.ascend_pd.roles.decode.json_args["--kv-transfer-config"] = { MooncakeConnectorV2: { kv_connector: null } };
  assert.throws(() => renderCommand(invalidTransfer, "default", "pd_cluster", "ascend_950dt", 1, [], strategies, taxonomy,
    ascendPdPools(), null, "ascend_pd", undefined, true), /PD decode:.*--kv-transfer-config/);
});

test("a four-axis preset exports the same ranks in static JSON, shared links and Markdown", () => {
  const recipe = ascendPdRecipe();
  const hardware = "ascend_950dt";
  const strategy = "multi_node_dep";
  recipe.presets = { four_axes: {
    label: "Two replicas on four nodes", hardware, strategy, dp: 2, pp: 2, pcp: 2, tp: 2,
    select: { nodes: 4 },
  } };
  const page = "https://example.org/test/Ascend-PD";
  const query = new URLSearchParams({ hardware, strategy, nodes: "4", preset: "four_axes", features: "none" });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const expected = renderCommand(recipe, "default", strategy, hardware, 4, [], strategies, taxonomy, null, null, "four_axes", undefined, true);
  assert.deepEqual(resolved.rendering, expected);
  assert.equal(expected.instance_topology.nodesPerReplica, 2);
  const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(md.includes("DP=2 · PP=2 · PCP=2 · TP=2"));
  for (const command of [expected.head_command, ...expected.worker_commands]) assert.ok(md.includes(command));
});

test("a shared PD point locks old node and rank links to the topology published by the static API", () => {
  const recipe = ascendPdRecipe();
  const hw = "ascend_950dt";
  const preset = recipe.presets.ascend_pd;
  preset.points = {
    dedicated: { default: true },
    shared: { shared_node: true, roles: { prefill: { nodes: 1 }, decode: { nodes: 1 } } },
  };
  const query = new URLSearchParams({ hardware: hw, strategy: "pd_cluster", preset: "ascend_pd", point: "shared",
    features: "none", nodes: "4", prefill_nodes: "3", decode_nodes: "2", prefill_rank: "2", decode_rank: "1" });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const pools = pickPdNodes(taxonomy.hardware_profiles[hw], recipe.variants.default, recipe, strategies, hw, "ascend_pd", "shared", "default");
  assert.deepEqual(pools, { prefill: 1, decode: 1 });
  const staticRendering = renderCommand(recipe, "default", "pd_cluster", hw, 1, [], strategies, taxonomy,
    pools, null, "ascend_pd", "shared", true);
  assert.deepEqual(resolved.rendering, staticRendering);
  assert.equal(resolved.rendering.shared_node, true);
  assert.equal(resolved.rendering.node_count, 1);
  assert.equal(resolved.selection.nodes, 1);
  assert.deepEqual(Object.fromEntries(resolved.selection.adjusted.map(({ param, used }) => [param, used])), {
    nodes: 1, prefill_nodes: 1, prefill_rank: 0, decode_nodes: 1, decode_rank: 0,
  });
  const page = "https://example.org/test/Ascend-PD";
  const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.match(md, /same host, `\$PD_WORKER_HOST`/);
  assert.doesNotMatch(md, /\$(?:PREFILL|DECODE)_NODE_1/);
  for (const role of ["prefill", "decode"]) {
    assert.ok(md.includes(staticRendering[role].command));
    assert.ok(md.includes(staticRendering[role].docker_command));
  }
  query.set("point", "dedicated");
  const dedicated = resolveSelection(recipe, query, strategies, taxonomy);
  assert.equal(dedicated.rendering.shared_node, undefined);
  assert.equal(dedicated.rendering.prefill.node_commands.length, 3);
  assert.equal(dedicated.rendering.decode.currentNode, 1);
});

function placedSelection(recipe, point, params) {
  const page = "https://example.org/test/Ascend-PD";
  const query = new URLSearchParams({ hardware: "ascend_910c", strategy: "pd_cluster", preset: "ascend_pd", point, features: "none", ...params });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  return { ...resolved, md };
}

test("physical hosts, instance commands and masks agree across static JSON and shared links", () => {
  const recipe = placedAscendPdRecipe();
  const { hardware, strategy } = recipe.presets.ascend_pd;
  for (const [point, hosts, total] of [["single", ["a3"], 8], ["split", ["a3", "a3b"], 12]]) {
    const pools = pickPdNodes(taxonomy.hardware_profiles[hardware], recipe.variants.default, recipe, strategies,
      hardware, "ascend_pd", point, "default");
    assert.deepEqual(pools, { prefill: 1, decode: 1 });
    const published = renderCommand(recipe, "default", strategy, hardware, 1, [], strategies, taxonomy,
      pools, null, "ascend_pd", point, true);
    assert.deepEqual(placedSelection(recipe, point).rendering, published);
    assert.deepEqual(published.pd_placement, { hosts, instance_count: 4, device_count: total });
    assert.equal(published.node_count, hosts.length);
    assert.equal(published.shared_node, undefined);

    const { rendering, selection, md } = placedSelection(recipe, point, { prefill_instance: "2" });
    const split = point === "split";
    assert.equal(selection.nodes, hosts.length);
    assert.deepEqual(selection.adjusted.map((a) => [a.param, a.used]), split ? [["prefill_instance", 1]] : []);
    assert.equal(rendering.prefill.host, hosts.at(-1));
    assert.deepEqual(rendering.prefill.devices, split ? [0, 1] : [12, 13]);
    assert.deepEqual(rendering.router, published.router);
    assert.match(md, /physical hosts? · 4 instances/);
    assert.ok(md.includes(`${total} assigned devices`));
    assert.ok(md.includes(rendering.router.command) && md.includes(rendering.router.dockerCommand));
    assert.doesNotMatch(md, /dedicated nodes|nodes total|Devices on each|\$(?:PREFILL|DECODE)_NODE_/);
    for (const role of ["prefill", "decode"]) {
      const pool = rendering[role];
      assert.deepEqual(pool.instances, published[role].instances);
      assert.deepEqual(pool.node_commands, pool.instances[pool.current_instance].node_commands);
      assert.deepEqual(pool.docker_argv, pool.node_commands[0].docker_argv);
      for (const { host, devices, node_commands } of pool.instances) {
        const [node] = node_commands;
        assert.deepEqual(node_commands.map((n) => n.node_rank), [0]);
        assert.equal(pool.poolGpus, devices.length);
        assert.equal(node.env.HCCL_IF_IP, "$HOST_" + host.toUpperCase());
        assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, devices.join(","));
        assert.deepEqual(node.docker_argv.filter((arg) => /^\/dev\/davinci\d+$/.test(arg)), devices.map((id) => `/dev/davinci${id}`));
        assert.ok(md.includes(`Host \`${host}\` uses \`${node.env.HCCL_IF_IP}\``));
        assert.ok(md.includes(`host \`${host}\` · devices ${devices.join(", ")}`));
        assert.ok(md.includes(node.command) && md.includes(node.docker_command));
      }
    }
  }
});

test("switching a 4P2D link to 4P1D resets stale coordinates and removes the second DP2 group", () => {
  const recipe = placedDpAscendPdRecipe();
  const two = placedSelection(recipe, "two_decode", { decode_instance: "1" });
  assert.deepEqual(two.rendering.decode.devices, [6, 7]);
  assert.match(two.rendering.router.command, /--decoder-ports 8200 8210/);
  assert.match(two.md, /1 physical host · 6 instances \(4 Prefill, 2 Decode\) · 8 assigned devices/);
  assert.ok(two.md.includes(two.rendering.decode.docker_command));

  const { rendering, selection, md } = placedSelection(recipe, "one_decode", {
    decode_instance: "1", nodes: "4", prefill_nodes: "2", decode_nodes: "3",
    prefill_rank: "1", decode_rank: "1", prefill_mode: "dep", decode_mode: "tp",
  });
  assert.deepEqual(Object.fromEntries(selection.adjusted.map(({ param, used }) => [param, used])), {
    nodes: 1, prefill_nodes: 1, decode_nodes: 1, prefill_rank: 0, decode_rank: 0,
    prefill_mode: "tp", decode_mode: "dep", decode_instance: 0,
  });
  assert.deepEqual(rendering.decode.devices, [4, 5]);
  assert.deepEqual(rendering.decode.instances, two.rendering.decode.instances.slice(0, 1));
  assert.match(rendering.router.command, /--decoder-ports 8200$/);
  assert.match(md, /1 physical host · 5 instances \(4 Prefill, 1 Decode\) · 6 assigned devices/);
  assert.doesNotMatch(md, /8210|13445|36500|\/dev\/davinci[67]\b/);
});

test("dedicated PD reports the node URL limit and the hardware floor separately", () => {
  const recipe = ascendPdRecipe();
  recipe.strategy_min_gpus = { dep: 32 };
  const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd",
    prefill_nodes: "40", decode_nodes: "1" });
  const { rendering, selection } = resolveSelection(recipe, query, strategies, taxonomy);
  assert.equal(rendering.prefill.nodes, 16);
  assert.equal(rendering.decode.nodes, 4);
  assert.match(selection.adjusted.find((a) => a.param === "prefill_nodes").reason, /above the 16-node URL limit/);
  assert.match(selection.adjusted.find((a) => a.param === "decode_nodes").reason, /minimum device count/);
});

test("PD reports the rendered rank for roles with and without an instance list", () => {
  const recipe = ascendPdRecipe();
  const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd",
    prefill_rank: "5", decode_rank: "5" });
  for (const instances of [false, true]) {
    if (instances) {
      recipe.presets.ascend_pd.roles.decode.instances = [{}, {}];
      query.set("decode_instance", "1");
      query.set("pd_router", "vllm");
      query.set("pd_connector", "nixl");
    }
    const { rendering, selection } = resolveSelection(recipe, query, strategies, taxonomy);
    for (const role of ["prefill", "decode"]) {
      assert.equal(selection.pd[role].rank, 3);
      assert.equal(rendering[role].currentNode, selection.pd[role].rank);
      assert.deepEqual(rendering[role].argv, rendering[role].node_commands[3].argv);
      const notes = selection.adjusted.filter((a) => a.param === `${role}_rank`);
      assert.equal(notes.length, 1);
      assert.equal(notes[0].used, 3);
    }
    if (instances) {
      assert.deepEqual(rendering.decode.node_commands, rendering.decode.instances[1].node_commands);
      for (const [param, used] of [["pd_router", "ascend"], ["pd_connector", "mooncake_ascend"]]) {
        const note = selection.adjusted.find((a) => a.param === param);
        assert.equal(note.used, used);
        assert.equal(note.reason, "incompatible with the selected instance layout");
      }
    }
  }
});

test("an inapplicable instance query reports its scope without rendering a null value", () => {
  const recipe = ascendPdRecipe();
  const page = "https://example.org/test/Ascend-PD";
  for (const [strategy, reason] of [["single_node_tp", "only available with `strategy=pd_cluster`"],
    ["pd_cluster", "only available when the preset declares decode instances"]]) {
    const query = new URLSearchParams({ hardware: "ascend_950dt", strategy, preset: "ascend_pd", decode_instance: "1" });
    const resolved = resolveSelection(recipe, query, strategies, taxonomy);
    assert.equal(resolved.selection.strategy, strategy);
    const note = resolved.selection.adjusted.find((a) => a.param === "decode_instance");
    assert.deepEqual(note, { param: "decode_instance", requested: "1", used: null, reason });
    const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
    assert.ok(md.split("\n").includes(`> **Note:** requested \`decode_instance=1\` is ${reason}.`));
  }
});

test("a dedicated PD point exports its device selection for each node in JSON and Markdown", () => {
  const recipe = ascendPdRecipe();
  const hw = recipe.presets.ascend_pd.hardware;
  recipe.presets.ascend_pd.points = {
    subset: { label: "Reserved devices", roles: { decode: { devices: [7, 5, 3, 1], tp: 2, nodes: 2 } } },
  };
  const query = new URLSearchParams({ hardware: hw, strategy: "pd_cluster", preset: "ascend_pd", point: "subset", features: "none" });
  const pools = pickPdNodes(taxonomy.hardware_profiles[hw], recipe.variants.default, recipe, strategies, hw, "ascend_pd", "subset", "default");
  const fromFile = renderCommand(recipe, "default", "pd_cluster", hw, 1, [], strategies, taxonomy,
    pools, null, "ascend_pd", "subset", true);
  assert.deepEqual(resolveSelection(recipe, query, strategies, taxonomy).rendering, fromFile);
  assert.deepEqual(fromFile.decode.devices, [7, 5, 3, 1]);
  assert.equal(fromFile.prefill.devices, undefined);
  query.set("decode_rank", "1");
  const selected = resolveSelection(recipe, query, strategies, taxonomy);
  assert.equal(selected.rendering.decode.currentNode, 1);
  assert.deepEqual(selected.rendering.decode.node_commands, fromFile.decode.node_commands);
  const page = "https://example.org/test/Ascend-PD";
  const md = selectionMarkdown(recipe, selected, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  for (const node of fromFile.decode.node_commands) assert.ok(md.includes(node.docker_command));
  assert.match(md, /7,\s*5,\s*3,\s*1/);
  assert.ok(md.includes("$DECODE_NODE_2"));
});

test("switching a multi-instance selection to a shared point resolves one host and both device halves", () => {
  const recipe = sharedAscendPdRecipe("ascend_950dt");
  const preset = recipe.presets.ascend_pd;
  delete preset.shared_node;
  Object.assign(preset.roles.prefill, { nodes: 1, devices: [6, 2], instances: [{}, {}] });
  preset.roles.decode.nodes = 1;
  preset.points = { dedicated: { label: "Dedicated" }, shared: { label: "Shared", shared_node: true } };
  const query = new URLSearchParams({ hardware: preset.hardware, strategy: preset.strategy,
    preset: "ascend_pd", point: "dedicated", prefill_instance: "1" });
  const dedicated = resolveSelection(recipe, query, strategies, taxonomy).rendering;
  assert.equal(dedicated.node_count, 3);
  assert.ok(!Object.hasOwn(dedicated, "pd_placement"));
  assert.ok(!Object.hasOwn(dedicated.prefill.instances[0], "host"));
  assert.ok(!Object.hasOwn(dedicated.prefill.instances[0], "devices"));
  assert.equal(dedicated.prefill.current_instance, 1);
  assert.deepEqual(dedicated.prefill.devices, [6, 2]);

  query.set("point", "shared");
  const { rendering, selection } = resolveSelection(recipe, query, strategies, taxonomy);
  assert.equal(rendering.node_count, 1);
  assert.equal(rendering.shared_node, true);
  assert.equal(rendering.prefill.instances, undefined);
  assert.deepEqual(rendering.prefill.devices, [0, 1, 2, 3]);
  assert.deepEqual(rendering.decode.devices, [4, 5, 6, 7]);
  assert.match(rendering.router.command, /\$PD_WORKER_HOST/);
  assert.ok(selection.adjusted.some((a) => a.param === "prefill_instance" && a.used === null));
});

test("dedicated pool node defaults use the devices and capacity selected for each role", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  const hw = preset.hardware;
  const profile = taxonomy.hardware_profiles[hw];
  const variant = recipe.variants.default;
  variant.vram_minimum_gb = profile.vram_gb / 2;
  preset.roles.prefill = { parallelism: "tp", devices: [7, 3] };
  preset.roles.decode = { parallelism: "dep", tp: 2, devices: [0, 2, 4, 6] };
  const query = new URLSearchParams({ hardware: hw, strategy: "pd_cluster", preset: "ascend_pd", features: "none" });
  for (const [floors, expected] of [[{}, { prefill: 2, decode: 1 }], [{ tp: 8, dep: 12 }, { prefill: 4, decode: 3 }]]) {
    recipe.strategy_min_gpus = floors;
    const nodes = pickPdNodes(profile, variant, recipe, strategies, hw, "ascend_pd", undefined, "default");
    assert.deepEqual(nodes, expected);
    const published = renderCommand(recipe, "default", "pd_cluster", hw, 1, [], strategies, taxonomy, nodes, null, "ascend_pd", undefined, true);
    assert.deepEqual(resolveSelection(recipe, query, strategies, taxonomy).rendering, published);
  }
});

test("PD JSON and Markdown contain every node independently of the selected rank", () => {
  const recipe = ascendPdRecipe();
  for (const role of ["prefill", "decode"]) recipe.presets.ascend_pd.roles[role].nodes = 8;
  const pools = (rank) => Object.fromEntries(Object.entries(ascendPdPools(rank)).map(([role, pool]) => [role, { ...pool, nodes: 8 }]));
  const flag = (argv, key) => argv[argv.lastIndexOf(key) + 1];
  const allowed = new Set(["command", "argv", "env", "nodes", "parallelism", "tp", "pp", "dpLocal", "dpSize", "poolGpus", "currentNode", "startRank", "docker_command", "docker_argv", "node_commands"]);
  const staticAt = (rank) => renderCommand(recipe, "default", "pd_cluster", "ascend_950dt", 1, [], strategies, taxonomy,
    pools(rank), null, "ascend_pd", undefined, true);
  const first = staticAt(0);
  for (const rank of [0, 7]) {
    const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd", features: "none", prefill_rank: String(rank), decode_rank: String(rank) });
    const resolved = resolveSelection(recipe, query, strategies, taxonomy);
    const r = resolved.rendering;
    assert.ok(r);
    assert.equal(r.pd_router, "ascend");
    assert.equal(r.orchestrator, undefined);
    assert.equal(r.prefill.tp, 16);
    assert.equal(r.decode.tp, 4);
    const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page: "https://example.org/test/Ascend-PD", json: "https://example.org/test/Ascend-PD.json" } });
    for (const role of ["prefill", "decode"]) {
      const p = r[role];
      assert.equal(p.nodes, 8);
      assert.ok(Object.keys(p).every((key) => allowed.has(key)), Object.keys(p).join(", "));
      assert.deepEqual(p.node_commands, first[role].node_commands, "the full pool must not depend on the selected rank");
      assert.deepEqual(p.node_commands, staticAt(rank)[role].node_commands, "static and query exports share every launch");
      assert.deepEqual(p.node_commands.map((node) => node.node_rank), [0, 1, 2, 3, 4, 5, 6, 7]);
      assert.deepEqual(p.argv, p.node_commands[rank].argv);
      for (const node of p.node_commands) {
        assert.ok(md.includes(node.command), `${role} node ${node.node_rank} missing from Markdown`);
        assert.ok(node.docker_command && node.docker_argv.includes("example/ascend:fixture"));
        assert.equal(node.env.HCCL_IF_IP, `$${role.toUpperCase()}_NODE_${node.node_rank + 1}`);
        assert.equal(flag(node.argv, role === "prefill" ? "--node-rank" : "--data-parallel-start-rank"), String(node.node_rank * (role === "decode" ? 2 : 1)));
      }
    }
    assert.doesNotMatch(md, /Start_Server|run_dp_template|launch_online_dp/);
    assert.ok(md.includes("- `prefill_rank`, `decode_rank`"));
    assert.ok(md.includes("- `pd_connector`"));
  }
  // The same export contract serves ordinary GPU pools, with their existing
  // hybrid DEP commands and without leaking UI layout state into JSON.
  const gpu = {
    hf_id: "test/GPU-PD", model: { model_id: "test/GPU-PD", architecture: "moe" },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    compatible_strategies: ["single_node_tp", "multi_node_dep", "pd_cluster"],
  };
  for (const hw of ["h200", "mi300x"]) {
    const r = renderCommand(gpu, "default", "pd_cluster", hw, 1, [], strategies, taxonomy,
      { prefill: { nodes: 2, parallelism: "tp" }, decode: { nodes: 2, parallelism: "dep" } });
    assert.equal(r.pd_router, "vllm");
    for (const role of ["prefill", "decode"]) {
      assert.ok(Object.keys(r[role]).every((key) => allowed.has(key)));
      assert.equal(r[role].node_commands.length, 2);
      assert.deepEqual(r[role].argv, r[role].node_commands[0].argv);
    }
    assert.equal(flag(r.prefill.argv, "--tensor-parallel-size"), "16");
    assert.equal(flag(r.decode.argv, "--data-parallel-size"), "16");
    assert.equal(flag(r.decode.node_commands[1].argv, "--data-parallel-start-rank"), "8");
    assert.ok(r.decode.argv.includes("--data-parallel-hybrid-lb"));
    assert.ok(!r.decode.argv.includes("--data-parallel-multi-port-external-lb"));
  }
});

test("variant hardware remove_env filters both PD pools' shell, Docker and JSON environments", () => {
  const recipe = ascendPdRecipe();
  recipe.meta.hardware.ascend_910b = "supported";
  recipe.presets.ascend_pd.hardware = "ascend_910b";
  recipe.model.base_env = { BASE_ONLY: "base", RESTORED: "base", VLLM_USE_RUST_FRONTEND: "1" };
  recipe.hardware_overrides = { npu: { extra_env: { GENERATION_ONLY: "npu" } } };
  const roleEnv = { VLLM_SSM_CONV_STATE_LAYOUT: "DS" };
  recipe.strategy_overrides = { pd_cluster: { prefill: { env: roleEnv }, decode: { env: roleEnv } } };
  recipe.presets.ascend_pd.roles.decode.env.RESTORED = "decode";
  const removed = ["BASE_ONLY", "GENERATION_ONLY", "VLLM_SSM_CONV_STATE_LAYOUT"];
  recipe.variants.a2 = {
    ...recipe.variants.default, supported_hardware: ["ascend_910b"],
    hardware_overrides: { ascend_910b: { remove_env: [...removed, "RESTORED", "VLLM_USE_RUST_FRONTEND"] } },
  };
  const query = new URLSearchParams({ variant: "a2", hardware: "ascend_910b", strategy: "pd_cluster", preset: "ascend_pd" });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  assert.equal(resolved.rendering.pd_router, "ascend");
  for (const role of ["prefill", "decode"]) {
    const pool = resolved.rendering[role];
    for (const node of [pool, ...pool.node_commands]) {
      for (const key of removed) {
        assert.ok(!Object.hasOwn(node.env, key), `${role} JSON contains ${key}`);
        assert.ok(!node.docker_argv.some((arg) => arg.startsWith(`${key}=`)), `${role} Docker argv contains ${key}`);
      }
      assert.equal(node.env.RESTORED, role === "decode" ? "decode" : undefined);
      assert.equal(node.env.VLLM_USE_RUST_FRONTEND, "0"); // Required by the Ascend router.
    }
  }
  const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page: "https://example.org/test/Ascend-PD" } });
  for (const key of removed) assert.ok(!md.includes(`${key}=`), `shell command contains ${key}`);
  assert.match(md, /export RESTORED=decode/);
  assert.match(md, /-e VLLM_USE_RUST_FRONTEND=0/);
});

test("variant hardware remove_env affects only the selected variant and device in text and Omni recipes", () => {
  for (const task of ["text", "omni"]) {
    const recipe = {
      meta: { tasks: [task], hardware: { ascend_910b: "supported", ascend_910c: "supported" } },
      model: { model_id: "example/model", base_env: { LAYOUT: "old", LAYOUT_BACKUP: "keep", ENGINE_MODE: "base" } },
      variants: { default: { precision: "bf16" }, tuned: { precision: "bf16" } },
      compatible_strategies: ["single_node_tp"],
    };
    const render = (variant, hardware) => {
      const { selection, rendering } = resolveSelection(recipe, new URLSearchParams({ variant, hardware }), strategies, taxonomy);
      assert.equal(selection.hardware, hardware);
      return rendering;
    };
    const otherVariant = render("default", "ascend_910b");
    const otherHardware = render("tuned", "ascend_910c");
    recipe.variants.tuned.hardware_overrides = { ascend_910b: { remove_env: ["LAYOUT", "MISSING"] } };
    const selected = render("tuned", "ascend_910b");
    assert.ok(!Object.hasOwn(selected.env, "LAYOUT"));
    assert.equal(selected.env.LAYOUT_BACKUP, "keep");
    assert.deepEqual(render("default", "ascend_910b"), otherVariant);
    assert.deepEqual(render("tuned", "ascend_910c"), otherHardware);
    recipe.hardware_overrides = { ascend_910b: { remove_env: ["ENGINE_MODE"] } };
    recipe.variants.tuned.hardware_overrides.ascend_910b.extra_env = { ENGINE_MODE: "tuned" };
    assert.equal(render("default", "ascend_910b").env.ENGINE_MODE, undefined);
    assert.equal(render("tuned", "ascend_910b").env.ENGINE_MODE, "tuned");
    assert.equal(render("tuned", "ascend_910c").env.ENGINE_MODE, "base");
  }
});

test("Omni variants inherit, replace or clear model base args", () => {
  for (const key of ["default", "alternate"]) {
    const recipe = {
      model: { model_id: "example/model", base_args: ["--max-model-len", "1024"] },
      variants: { [key]: {} },
    };
    const command = () => resolveOmniCommand(recipe, key, { extraArgs: ["--port", "9000"] }, taxonomy.hardware_profiles.h200, "h200").command;
    assert.match(command(), /--max-model-len 1024/);
    recipe.variants[key].base_args = ["--max-model-len", "2048"];
    assert.match(command(), /--max-model-len 2048/);
    recipe.variants[key].base_args = [];
    assert.doesNotMatch(command(), /--max-model-len/);
    assert.match(command(), /--port 9000/);
    assert.match(command(), /--omni/);
  }
});

test("installation exports use the higher model or variant minimum", () => {
  for (const [modelMin, variantMin, expected] of [
    ["0.40.0", "0.31.0", "0.40.0"], ["0.9.0", "0.10.0", "0.10.0"],
    [undefined, "0.31.0", "0.31.0"], ["0.31.0", undefined, "0.31.0"],
    ["0.31.0", "0.31.0", "0.31.0"],
  ]) {
    const recipe = {
      hf_id: "example/model",
      model: { model_id: "example/model", min_vllm_version: modelMin, nightly_required: true },
      variants: { default: { precision: "bf16", vram_minimum_gb: 1, min_vllm_version: variantMin } },
      compatible_strategies: ["single_node_tp"],
    };
    const resolved = resolveSelection(recipe, new URLSearchParams("hardware=h200"), strategies, taxonomy);
    const md = selectionMarkdown(recipe, resolved, {
      strategies, taxonomy, urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
    });
    assert.ok(md.includes(`Requires vLLM >= ${expected}`));
    assert.ok(synthesizeInstall(recipe, recipe.variants.default).pip.note.startsWith(`vLLM ${expected} `));
  }
});

test("default nightly pip instructions follow the vLLM wheel index", () => {
  for (const [model, variant] of [
    [{ nightly_required: true }, {}],
    [{}, { nightly_required: true }],
  ]) {
    const { pip } = synthesizeInstall({ model }, variant);
    assert.match(pip.command, /uv pip install -U vllm --torch-backend=auto/);
    assert.match(pip.command, /--extra-index-url https:\/\/wheels\.vllm\.ai\/nightly$/);
    // `--pre` would apply to every dependency, not just vllm.
    assert.doesNotMatch(pip.command, /--pre\b|download\.pytorch\.org|unsafe-best-match/);
    assert.match(pip.note, /CUDA 13\.2/);
  }
});

test("Markdown respects pip availability and hardware-specific installers", () => {
  const recipe = {
    hf_id: "example/model", meta: { hardware: { ironwood: "supported", arc_pro_b60: "supported" } },
    model: { model_id: "example/model", install: { pip: { command: "recipe-pip-install" } } },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    compatible_strategies: ["single_node_tp"],
  };
  const markdown = (hardware) => {
    const resolved = resolveSelection(recipe, new URLSearchParams({ hardware }), strategies, taxonomy);
    assert.equal(resolved.selection.hardware, hardware);
    return selectionMarkdown(recipe, resolved, {
      strategies, taxonomy, urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
    });
  };
  assert.ok(markdown("h200").includes("recipe-pip-install"));
  for (const hardware of ["ironwood", "arc_pro_b60"]) assert.ok(!markdown(hardware).includes("recipe-pip-install"));
  recipe.variants.default.hardware_overrides = { h200: { install: { pip: false } } };
  assert.ok(!markdown("h200").includes("recipe-pip-install"));
  recipe.model.install.pip = false;
  for (const hardware of ["h200", "ironwood", "arc_pro_b60"]) {
    recipe.variants.default.hardware_overrides = { [hardware]: { install: { pip: { command: "hardware-pip-install" } } } };
    assert.ok(markdown(hardware).includes("hardware-pip-install"));
  }
});

test("one PPU image supplies the resolved Docker version on both cards", () => {
  const recipe = {
    hf_id: "example/model",
    meta: { hardware: { "810e": "supported", m890: "supported" } },
    model: { model_id: "example/model", min_vllm_version: "0.34.0", nightly_required: true },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1, hardware_overrides: {
      ppu: { docker_image: "example/ppu:tag", docker_serve_command: "vllm serve",
        install: { pip: false, docker: { vllm_version: "0.32.0" } } },
    } } },
    compatible_strategies: ["single_node_tp"],
  };
  for (const hw of ["810e", "m890", "h200"]) {
    const result = resolveSelection(recipe, new URLSearchParams(`hardware=${hw}`), strategies, taxonomy);
    const isPpu = hw !== "h200";
    assert.equal(result.rendering.docker_vllm_version, isPpu ? "0.32.0" : undefined);
    assert.equal(result.rendering.docker_image, isPpu ? "example/ppu:tag" : "vllm/vllm-openai:nightly");
    const md = selectionMarkdown(recipe, result, {
      strategies, taxonomy, urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
    });
    assert.equal(md.includes("Docker build: vLLM 0.32.0."), isPpu);
  }
});

test("explicit empty feature selections stay off", () => {
  const recipe = {
    hf_id: "example/model",
    model: { model_id: "example/model" },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    compatible_strategies: ["single_node_tp"],
    features: { reasoning: { args: ["--reasoning-parser", "example"] } },
  };
  const resolve = (q) => resolveSelection(recipe, new URLSearchParams(q), strategies, taxonomy);
  assert.deepEqual(resolve("hardware=h200").selection.features, ["reasoning"]);
  for (const features of ["", "none"]) {
    const result = resolve(`hardware=h200&features=${features}`);
    assert.deepEqual(result.selection.features, []);
    assert.equal(result.rendering.argv.includes("--reasoning-parser"), false);
  }
  const md = selectionMarkdown(recipe, resolve("hardware=h200&features=none"), {
    strategies, taxonomy, urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
  });
  assert.match(md, /^Configuration: .*features none/m);
  assert.ok(md.includes("`features=none`"));
});

test("docker-disabled recipes omit containers across deployment layouts", () => {
  const recipe = {
    hf_id: "example/model",
    model: { model_id: "example/model", install: { docker: false } },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    compatible_strategies: ["single_node_tp", "multi_node_tp", "pd_cluster"],
  };
  const amd = computeDockerMeta(recipe, recipe.variants.default, taxonomy.hardware_profiles.mi300x, "mi300x");
  assert.equal(amd.brandKey, "amd");
  assert.ok(amd.gpuFlags.includes("/dev/kfd"));
  assert.equal(amd.image, null);

  for (const query of [
    "hardware=h200&strategy=single_node_tp",
    "hardware=h200&strategy=multi_node_tp&nodes=2",
    "hardware=h200&strategy=single_node_tp&kv_offload=kv_store_distributed_mooncake",
    "hardware=h200&strategy=pd_cluster&prefill_nodes=1&decode_nodes=1",
  ]) {
    const result = resolveSelection(recipe, new URLSearchParams(query), strategies, taxonomy).rendering;
    assert.equal(result.docker_image, null);
    if (result.deploy_type === "multi_node") {
      assert.deepEqual(result.worker_docker_commands, [null]);
      assert.deepEqual(result.worker_docker_argvs, [null]);
    }
    const containers = result.deploy_type === "pd_cluster" ? [result.prefill, result.decode] : [result];
    for (const container of containers) {
      const commands = Object.keys(container).filter((key) => key.endsWith("docker_command"));
      assert.ok(commands.length > 0);
      for (const key of commands) {
        assert.equal(container[key], null);
        assert.equal(container[key.replace(/_command$/, "_argv")], null);
      }
    }
    assert.deepEqual(JSON.parse(JSON.stringify(result)), result);
  }

  const query = new URLSearchParams("hardware=gb300&strategy=pd_cluster&pd_router=smg");
  const { router } = resolveSelection(recipe, query, strategies, taxonomy).rendering;
  assert.match(router.command, /smg launch/);
  assert.ok(!Object.hasOwn(router, "dockerCommand"));
  assert.ok(!Object.hasOwn(router, "dockerInstall"));
});

test("an exact-GPU shm override reaches JSON and Markdown Docker exports", () => {
  const hardware = "ascend_910b";
  const recipe = {
    hf_id: "example/model",
    meta: { hardware: { [hardware]: "supported" } },
    model: { model_id: "example/model" },
    variants: { default: {
      precision: "bf16", vram_minimum_gb: 1,
      hardware_overrides: { [hardware]: { docker_image: "example/ascend:test", docker_shm_size: "320g" } },
    } },
    compatible_strategies: ["single_node_tp", "pd_cluster"],
  };
  const resolve = (params = {}) => resolveSelection(recipe, new URLSearchParams({ hardware, ...params }), strategies, taxonomy);
  const shmSize = (argv) => argv[argv.lastIndexOf("--shm-size") + 1];
  const resolved = resolve();
  const rendering = resolved.rendering;
  assert.match(rendering.docker_command, /--shm-size=320g/);
  assert.doesNotMatch(rendering.docker_command, /--shm-size=16g/);
  assert.equal(shmSize(rendering.docker_argv), "320g");
  assert.equal(rendering.docker_argv.includes("16g"), false);
  const markdown = selectionMarkdown(recipe, resolved, {
    strategies, taxonomy,
    urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
  });
  assert.ok(markdown.includes(rendering.docker_command));

  const pdResolved = resolve({ strategy: "pd_cluster", prefill_nodes: "1", decode_nodes: "1" });
  for (const role of ["prefill", "decode"]) {
    const pool = pdResolved.rendering[role];
    assert.match(pool.docker_command, /--shm-size=320g/);
    assert.doesNotMatch(pool.docker_command, /--shm-size=16g/);
    assert.equal(shmSize(pool.docker_argv), "320g");
  }
  const pdMarkdown = selectionMarkdown(recipe, pdResolved, {
    strategies, taxonomy,
    urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
  });
  assert.ok(pdMarkdown.includes(pdResolved.rendering.prefill.docker_command));
  assert.ok(pdMarkdown.includes(pdResolved.rendering.decode.docker_command));

  delete recipe.variants.default.hardware_overrides[hardware].docker_shm_size;
  const fallback = resolve().rendering;
  assert.match(fallback.docker_command, /--shm-size=16g/);
  assert.equal(shmSize(fallback.docker_argv), "16g");
});

test("host IPC reaches every Ascend PD worker in JSON and Markdown", () => {
  const recipe = ascendPdRecipe();
  const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd" });
  const baseline = resolveSelection(recipe, query, strategies, taxonomy).rendering;
  recipe.variants.default.hardware_overrides = { ascend_950dt: { docker_ipc: "host", docker_shm_size: "512g" } };
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const { rendering } = resolved;
  const markdown = selectionMarkdown(recipe, resolved, {
    strategies, taxonomy,
    urls: { page: "https://example.org/test/Ascend-PD", json: "https://example.org/test/Ascend-PD.json" },
  });
  assert.equal(rendering.pd_router, "ascend");
  assert.deepEqual(rendering.router, baseline.router);
  for (const pool of [rendering.prefill, rendering.decode]) {
    for (const node of [pool, ...pool.node_commands]) {
      const ipcIndex = node.docker_argv.indexOf("--ipc=host");
      assert.ok(ipcIndex > 0 && ipcIndex < node.docker_argv.indexOf(rendering.docker_image));
      assert.ok(!node.docker_argv.includes("--shm-size"));
      assert.match(node.docker_command, /--ipc=host\b/);
      assert.doesNotMatch(node.docker_command, /--shm-size/);
      assert.ok(markdown.includes(node.docker_command));
    }
  }
});

// Build-only annotations the static files add around a rendering.
const strip = ({ strategy_spec, hardware_profile, alternatives, by_hardware, ...rest }) => rest;

// Static renderings the builder can't select, so no page query reaches them:
// a single-node layout where the model needs more than one node (the builder
// opens on 2 nodes and disables 1), a single-node command at node_count > 1,
// or a serving strategy `strategy_hardware` rules out on that GPU.
function builderReachable(recipe, r) {
  const hw = taxonomy.hardware_profiles?.[r.hardware];
  const variant = recipe.variants?.[r.variant] || {};
  const serving = r.deploy_type === "kv_store_lb" ? r.serving_strategy : r.strategy;
  if (r.node_count === 1 && needsMultiNode(recipe, strategies, hw, variant, r.hardware)) return false;
  if (r.node_count > 1 && strategies[serving]?.deploy_type === "single_node") return false;
  return isStrategySupportedOnHardware(recipe, serving, hw, r.hardware);
}

// The page query that selects a static rendering.
function queryFor(r) {
  const q = new URLSearchParams({ hardware: r.hardware, nodes: String(r.node_count) });
  if (r.variant !== "default") q.set("variant", r.variant);
  if (r.deploy_type === "kv_store_lb") {
    q.set("strategy", r.serving_strategy);
    q.set("kv_offload", r.strategy);
  } else {
    q.set("strategy", r.strategy);
  }
  if (r.deploy_type === "pd_cluster") {
    q.set("prefill_nodes", String(r.prefill?.nodes ?? 1));
    q.set("decode_nodes", String(r.decode?.nodes ?? 1));
  }
  return q;
}

test("promoted JSON describes the checkpoint at its own URL", () => {
  for (const { json, derived_from } of readJson("models.json")) {
    if (!derived_from) continue;
    const checkpoint = readJson(json.slice(1));
    const variant = checkpoint.variants.default;
    const parent = readJson(`${derived_from}.json`);
    if (variant.base_args) assert.deepEqual(checkpoint.model.base_args, variant.base_args, json);
    if (variant.min_vllm_version) {
      assert.ok(!versionBelow(checkpoint.model.min_vllm_version, variant.min_vllm_version), json);
    }
    if (variant.supported_frontends) {
      assert.equal(checkpoint.model.default_frontend, resolveFrontend(parent, undefined, taxonomy, variant), json);
      for (const id of Object.keys(taxonomy.frontends)) {
        assert.equal(isFrontendSupported(checkpoint, id, variant), isFrontendSupported(parent, id, variant), json);
      }
    }
    if (variant.supported_features) {
      const expected = Object.keys(parent.features || {}).filter((f) => variant.supported_features.includes(f));
      assert.deepEqual(Object.keys(checkpoint.features || {}), expected, json);
    }
    assert.deepEqual(validateContextEntries(checkpoint), [], json);
  }
});

test("resolveSelection renders every static per-hardware rendering identically", () => {
  const mismatches = [];
  let checked = 0;
  let unreachable = 0;
  for (const recipe of getAllRecipes()) {
    const parent = path.join(PUBLIC, `${recipe.hf_id}.json`);
    if (!fs.existsSync(parent)) continue;
    const byHw = readJson(`${recipe.hf_id}.json`).recommended_command?.by_hardware || {};
    for (const hwPath of Object.values(byHw)) {
      const rec = readJson(hwPath.slice(1));
      const renderings = [rec, ...Object.values(rec.alternatives || {}).map((p) => readJson(p.slice(1)))];
      for (const expected of renderings) {
        // Legacy PD can have no Nodes-row equivalent. Explicit instance
        // placement fixes the layout, so its physical host count must agree.
        if (expected.deploy_type === "pd_cluster" && !expected.pd_placement) continue;
        if (!builderReachable(recipe, expected)) { unreachable++; continue; }
        const q = queryFor(expected);
        const got = resolveSelection(recipe, q, strategies, taxonomy).rendering;
        checked++;
        try {
          assert.deepEqual(strip(got || {}), strip(expected));
        } catch {
          mismatches.push(`/${recipe.hf_id}.json?${q}`);
        }
      }
    }
  }
  console.log(`  ${checked} renderings checked, ${unreachable} not selectable in the builder skipped`);
  assert.ok(checked > 1000, `only ${checked} renderings checked`);
  assert.deepEqual(mismatches, [], `${mismatches.length}/${checked} renderings differ:\n  ${mismatches.slice(0, 20).join("\n  ")}`);
});

test("the builder's multi-node start matches resolveSelection, so a shared link and its .md agree", () => {
  const mismatches = [];
  let checked = 0;
  for (const recipe of getAllRecipes()) {
    if (recipe.meta?.tasks?.includes("omni")) continue;
    // A recipe with no multi-node strategy stays on one node, whatever fits.
    const offered = effectiveCompatibleStrategies(recipe);
    if (!offered.some((s) => ["multi_node", "pd_cluster"].includes(strategies[s]?.deploy_type))) continue;
    for (const [hwId, hw] of Object.entries(taxonomy.hardware_profiles)) {
      // A preset's `select.nodes` moves the count on its own GPU, in both.
      if (Object.values(recipe.presets || {}).some((p) => p.hardware === hwId)) continue;
      if (hw.restricted && !recipe.meta?.hardware?.[hwId]) continue;
      if (recipe.meta?.hardware?.[hwId] === "unsupported" || !isHardwareScalable(hw)) continue;
      // The builder initializes its variant from the hardware-only link before
      // deciding whether it needs multiple nodes. Do not size the default
      // checkpoint when the link selects a different, hardware-specific one.
      const variantKey = pickLinkedVariant(recipe, null, hwId, taxonomy.hardware_profiles);
      const variant = recipe.variants?.[variantKey];
      if (!variant || !needsMultiNode(recipe, strategies, hw, variant, hwId)) continue;
      for (const requested of [null, ...offered.filter((s) => strategies[s]?.deploy_type === "multi_node")]) {
        if (requested && !isStrategySupportedOnHardware(recipe, requested, hw, hwId)) continue;
        const q = new URLSearchParams({ hardware: hwId, ...(requested ? { strategy: requested } : {}) });
        const { selection } = resolveSelection(recipe, q, strategies, taxonomy);
        if (selection.hardware !== hwId) continue;
        checked++;
        const start = multiNodeFloor(recipe, strategies, hw, hwId, requested);
        if (selection.variant !== variantKey || (selection.strategy !== "pd_cluster" && selection.nodes !== start)) {
          mismatches.push(`/${recipe.hf_id}?${q}: builder ${variantKey}/${start}, resolveSelection ${selection.variant}/${selection.nodes}`);
        }
      }
    }
  }
  assert.ok(checked > 100, `only ${checked} selections checked`);
  assert.deepEqual(mismatches, [], `${mismatches.length}/${checked} differ:\n  ${mismatches.slice(0, 20).join("\n  ")}`);
});

test("resolveSelection renders every preset point identically from ?preset=&point=", () => {
  const mismatches = [];
  let checked = 0;
  // Legacy PD node_count can be nominal. Explicit placement always
  // declares the physical host count in both the file and the shared link.
  const stripPoint = (r) => {
    const { label, concurrency, description, ...rest } = strip(r);
    if (rest.deploy_type === "pd_cluster" && !rest.pd_placement) delete rest.node_count;
    return rest;
  };
  for (const recipe of getAllRecipes()) {
    for (const key of Object.keys(recipe.presets || {})) {
      const rel = `${recipe.hf_id}/presets/${key}.json`;
      if (!fs.existsSync(path.join(PUBLIC, rel))) continue;
      for (const [point, expected] of Object.entries(readJson(rel).points || {})) {
        // PD with co-located pools (pdNodes null, nodes 0) has no Nodes-row
        // equivalent, as in the per-hardware check above.
        if (expected.deploy_type === "pd_cluster" && !expected.shared_node
          && (expected.prefill?.nodes === 0 || expected.decode?.nodes === 0)) continue;
        const q = new URLSearchParams({ hardware: expected.hardware, strategy: expected.serving_strategy || expected.strategy, preset: key });
        if (point !== "default") q.set("point", point);
        if (expected.variant !== "default") q.set("variant", expected.variant);
        if (expected.deploy_type === "pd_cluster") {
          q.set("prefill_nodes", String(expected.prefill.nodes));
          q.set("decode_nodes", String(expected.decode.nodes));
        } else if (expected.node_count > 1) {
          q.set("nodes", String(expected.node_count));
        }
        const got = resolveSelection(recipe, q, strategies, taxonomy).rendering;
        checked++;
        try {
          assert.deepEqual(stripPoint(got || {}), stripPoint(expected));
        } catch {
          mismatches.push(`/${recipe.hf_id}.json?${q}`);
        }
      }
    }
  }
  assert.ok(checked > 50, `only ${checked} preset points checked`);
  assert.deepEqual(mismatches, [], `${mismatches.length}/${checked} preset points differ:\n  ${mismatches.slice(0, 20).join("\n  ")}`);
});


const localRecipe = {
  hf_id: "example/model",
  model: { model_id: "example/model", base_args: ["--trust-remote-code"] },
  compatible_strategies: ["single_node_tp"],
  features: {
    tool_calling: { args: ["--enable-auto-tool-choice"] },
    reasoning: { args: ["--reasoning-parser", "example"] },
    unsupported: { args: ["--unsupported"] },
  },
  variants: {
    local: {
      precision: "int4", vram_minimum_gb: 4, supported_hardware: ["local"],
      base_args: ["--host", "127.0.0.1"],
      supported_frontends: ["python"], supported_features: ["tool_calling", "reasoning"],
      install: { pip: { command: "install-example-runtime" }, docker: false },
    },
  },
  notes: [{ when: { hardware: ["local"], variants: ["local"] }, body: "Local memory guidance." }],
};
const localTaxonomy = {
  ...taxonomy,
  hardware_profiles: {
    local: { brand: "Example", generation: "example", gpu_count: 1, vram_gb: 16, scalable: false, requires_kv_offload_opt_in: true },
  },
};

test("variant configuration is preserved in JSON and Markdown selections", () => {
  const params = { hardware: "local", variant: "local", frontend: "rust" };
  for (const features of [[], ["tool_calling"], ["reasoning"], ["tool_calling", "reasoning"]]) {
    const q = new URLSearchParams({ ...params, features: features.join(",") });
    const resolved = resolveSelection(localRecipe, q, strategies, localTaxonomy);
    const r = resolved.rendering;
    assert.deepEqual(resolved.selection.features, features);
    assert.deepEqual(resolved.options.features, ["tool_calling", "reasoning"]);
    assert.equal(resolved.selection.frontend, "python");
    assert.equal(r.argv.includes("--enable-auto-tool-choice"), features.includes("tool_calling"));
    assert.equal(r.argv.includes("--reasoning-parser"), features.includes("reasoning"));
    assert.equal(r.argv.includes("--trust-remote-code"), false);
    assert.equal(r.argv.includes("--unsupported"), false);
  }

  const resolved = resolveSelection(localRecipe, new URLSearchParams(params), strategies, localTaxonomy);
  const { rendering } = resolved;
  assert.equal(rendering.install.pip.command, "install-example-runtime");
  assert.equal(rendering.install.docker, undefined);
  assert.equal(rendering.docker_image, null);
  assert.equal(rendering.docker_command, null);
  const md = selectionMarkdown(localRecipe, resolved, {
    strategies, taxonomy: localTaxonomy,
    urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
  });
  assert.ok(md.includes("install-example-runtime"));
  assert.ok(md.includes("Local memory guidance."));
  assert.ok(!md.includes("Docker image:"));
});

test("variant switches restore newly available defaults and preserve shared choices", () => {
  const previous = { supported_features: ["tool_calling", "reasoning"] };
  const defaults = new Set(["tool_calling", "reasoning", "encoder_parallel"]);
  const next = restoreVariantDefaults(["reasoning"], previous, defaults);
  assert.deepEqual(next, ["reasoning", "encoder_parallel"]);
  assert.deepEqual(restoreVariantDefaults(next, previous, defaults), next);
  assert.deepEqual(restoreVariantDefaults([], {}, defaults), []);
  const textOnly = ["reasoning", "text_only"];
  assert.deepEqual(restoreVariantDefaults(textOnly, previous, defaults), textOnly);
});

test("variant defaults respect preset and point opt-outs", () => {
  const previous = { supported_features: ["reasoning"] };
  const defaults = ["reasoning", "encoder_parallel"];
  const recipe = { presets: { tuned: {
    hardware: "h200", default: true, select: { features: { encoder_parallel: true } },
    points: { off: { default: true, select: { features: { encoder_parallel: false } } }, on: {} },
  } } };
  for (const [hw, pick, point, expected] of [
    ["h200", null, null, []], ["h200", null, "on", ["encoder_parallel"]],
    ["h200", "baseline", null, ["encoder_parallel"]], ["mi300x", null, null, ["encoder_parallel"]],
  ]) {
    const select = presetSelect(recipe, resolvePresetKey(recipe, hw, "single_node_tp", pick, "default"), point);
    assert.deepEqual(restoreVariantDefaults([], previous, defaults, select?.features), expected);
  }
  assert.deepEqual(restoreVariantDefaults(["encoder_parallel"], previous, defaults, { encoder_parallel: false }), ["encoder_parallel"]);
});

test("variant fallbacks are reported in JSON and Markdown", () => {
  const resolve = (params) => resolveSelection(localRecipe,
    new URLSearchParams({ hardware: "local", variant: "local", ...params }), strategies, localTaxonomy);
  const result = resolve({ frontend: "rust", features: "reasoning,unsupported" });
  assert.deepEqual(result.selection.adjusted.map(({ param, requested, used }) => ({ param, requested, used })), [
    { param: "frontend", requested: "rust", used: "python" },
    { param: "features", requested: "reasoning,unsupported", used: "reasoning" },
  ]);
  const md = selectionMarkdown(localRecipe, result, {
    strategies, taxonomy: localTaxonomy,
    urls: { page: "https://example.org/example/model", json: "https://example.org/example/model.json" },
  });
  assert.ok(md.includes("requested `frontend=rust`"));
  assert.ok(md.includes("requested `features=reasoning,unsupported`"));
  for (const features of ["", "none", "reasoning"]) {
    assert.deepEqual(resolve({ frontend: "python", features }).selection.adjusted, []);
  }
});

test("Auto renders no frontend variable; Rust and Python force a side", () => {
  const recipe = { ...localRecipe, variants: { local: { ...localRecipe.variants.local, supported_frontends: undefined } } };
  const render = (params) => resolveSelection(recipe,
    new URLSearchParams({ hardware: "local", variant: "local", features: "tool_calling", ...params }), strategies, localTaxonomy);
  for (const [params, frontend, env] of [
    [{}, "auto", undefined],
    [{ frontend: "rust" }, "rust", "1"],
    [{ frontend: "python" }, "python", "0"],
  ]) {
    const { selection, rendering } = render(params);
    assert.equal(selection.frontend, frontend);
    assert.equal(rendering.env.VLLM_USE_RUST_FRONTEND, env);
    // Python still needs the flag, and Auto may pick Python.
    assert.ok(rendering.argv.includes("--enable-auto-tool-choice"));
  }
  const rustDefault = { ...recipe, model: { ...recipe.model, default_frontend: "rust" } };
  const { selection } = resolveSelection(rustDefault,
    new URLSearchParams({ hardware: "local", variant: "local" }), strategies, localTaxonomy);
  assert.equal(selection.frontend, "rust");
  // A variant without a usable Rust frontend forces Python, whatever the recipe default.
  for (const model of [localRecipe.model, rustDefault.model]) {
    const { selection, rendering } = resolveSelection({ ...localRecipe, model },
      new URLSearchParams({ hardware: "local", variant: "local" }), strategies, localTaxonomy);
    assert.equal(selection.frontend, "python");
    assert.equal(rendering.env.VLLM_USE_RUST_FRONTEND, "0");
  }
});

test("a preset that pins its own image may name a frontend the variant's install lacks", () => {
  const recipe = { ...localRecipe, presets: {
    pinned: { label: "Pinned", hardware: "local", strategy: "single_node_tp", image: "example/runtime:rust", select: { frontend: "rust" } },
    unnamed: { label: "Unnamed", hardware: "local", strategy: "single_node_tp", image: "example/runtime:other" },
    inherited: { label: "Inherited", hardware: "local", strategy: "single_node_tp", select: { frontend: "rust" } },
  } };
  recipe.model = { ...recipe.model, default_frontend: "rust" };
  for (const [preset, frontend, env] of [["pinned", "rust", "1"], ["unnamed", "python", "0"], ["inherited", "python", "0"]]) {
    const { selection, rendering } = resolveSelection(recipe,
      new URLSearchParams({ hardware: "local", variant: "local", preset }), strategies, localTaxonomy);
    assert.equal(selection.frontend, frontend);
    assert.equal(rendering.env.VLLM_USE_RUST_FRONTEND, env);
  }
});

test("Apple hardware disables Docker even without a recipe opt-out", () => {
  const variant = { install: { pip: { command: "install-mlx" } } };
  const meta = computeDockerMeta({}, variant, taxonomy.hardware_profiles.apple_16gb, "apple_16gb");
  assert.equal(meta.brandKey, "apple");
  assert.equal(meta.dockerEnabled, false);
  assert.equal(meta.image, null);
  assert.equal(meta.gpuFlags, "");
  assert.deepEqual(synthesizeInstall({}, variant, meta), { pip: { command: "install-mlx" } });
});

test("KV offload follows profile opt-in without depending on the backend name", () => {
  const q = new URLSearchParams({ hardware: "local", variant: "local", kv_offload: "simple" });
  const render = (t) => resolveSelection(localRecipe, q, strategies, t).rendering;
  assert.equal(render(localTaxonomy).argv.includes("--kv-transfer-config"), false);
  const allowed = structuredClone(localTaxonomy);
  allowed.kv_offload.simple.brands = ["Example"];
  assert.equal(render(allowed).argv.includes("--kv-transfer-config"), true);
});

test("a published preset serves exactly the variant that runs on its hardware", () => {
  const wrong = [];
  let checked = 0;
  for (const recipe of getAllRecipes()) {
    for (const [key] of Object.entries(recipe.presets || {})) {
      const rel = `${recipe.hf_id}/presets/${key}.json`;
      // A preset is skipped for several reasons upstream (no variant runs on
      // its hardware, every point was unreachable), so absence is not an error
      // — but only what IS published is held to the rule below.
      if (!fs.existsSync(path.join(PUBLIC, rel))) continue;
      const published = readJson(rel);
      const profile = taxonomy.hardware_profiles?.[published.hardware];
      const variant = recipe.variants?.[published.variant];
      if (!profile) continue;
      checked++;
      // Independent of how the build picked the variant: whatever it published
      // must run on the hardware the file names. Serving a checkpoint the
      // recipe's own `supported_hardware` / precision rule excludes points
      // readers at a command that cannot start. The shared predicate is the one
      // the builder and the build's variant fallback use, so this stays correct
      // when the rule gains a term — it already carries `arch:` selectors in
      // `supported_hardware`, `requires_variant_opt_in` and single-node fit,
      // none of which a hand-written `includes()` sees.
      const runs = variant && variantRunsOnHardware(profile, variant, published.hardware);
      if (!runs) wrong.push(`/${rel} serves ${published.variant} on ${published.hardware}, where the recipe does not run it`);
    }
  }
  assert.ok(checked > 0, "no published presets checked");
  assert.deepEqual(wrong, [], wrong.join("\n  "));
});

