import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { buildDockerArgv, buildDockerRun, computeDockerMeta, pdConnectorKey, pdConnectorUnavailableReason, resolveCommand } from "../src/lib/command-synthesis.js";
import { applyPresetArgOps, validatePresets } from "../src/lib/recipe-presets.js";
import { pickPdNodes, renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";
import { contentDir } from "../src/lib/content-root.js";
import { detectPlaceholdersAll, substitute } from "../src/lib/cluster-endpoints.js";
import { ascendPdPools, ascendPdRecipe, sharedAscendPdRecipe } from "./fixtures/ascend-pd.mjs";
import { placedAscendPdRecipe, placedDpAscendPdRecipe } from "./fixtures/pd-instance-placement.mjs";

// Recipes live in their source repos; read the assembled tree (run
// build-recipes-api or assemble-content first).
const read = (file) => yaml.load(fs.readFileSync(path.join(contentDir(), file), "utf8"));
const recipe = read("models/XiaomiMiMo/MiMo-V2.6-Flash-RL.yaml");
const taxonomy = read("taxonomy.yaml");
const strategies = Object.fromEntries(["strategies", "kv_store"].flatMap((dir) => fs.readdirSync(path.join(contentDir(), dir))
  .filter((file) => file.endsWith(".yaml"))
  .map((file) => { const s = read(`${dir}/${file}`); return [s.name, s]; })));
// The connector catalog belongs to this renderer, not a remote content source.
strategies.pd_cluster = yaml.load(fs.readFileSync(new URL("../strategies/pd_cluster.yaml", import.meta.url), "utf8"));
const flag = (argv, key) => argv[argv.lastIndexOf(key) + 1];
const pools = { prefill: { nodes: 1 }, decode: { nodes: 1 } };
const resolve = (strats, kvOffload = null) =>
  resolveCommand(recipe, "default", "pd_cluster", "gb300", [], strats, taxonomy, [], 1, pools, {}, kvOffload);
// resolveCommand's positional tail: … frontend, pdRouter, pdTransport, dcp, preset, point, pdConnector.
const pick = ({ hw = "gb300", connector = null, router = null, kv = null } = {}) =>
  resolveCommand(recipe, "default", "pd_cluster", hw, [], strategies, taxonomy, [], 1, pools, {}, kv, null, undefined, router, "http", null, undefined, undefined, connector);
const kvCfg = (r, role) => JSON.parse(flag(r[role].argv, "--kv-transfer-config"));

test("the default connector is the one marked default, else the first", () => {
  const pd = strategies.pd_cluster;
  assert.equal(pdConnectorKey(pd), "nixl");
  assert.equal(pdConnectorKey(pd, "nope"), "nixl");
  assert.equal(pdConnectorKey({ connectors: { a: {}, b: {} } }), "a");
  assert.equal(pdConnectorKey({ connectors: { a: {}, b: { default: true } } }), "b");
  assert.equal(pdConnectorKey({}), null);
  for (const hw of ["ascend_950dt", "ascend_910c"]) {
    const r = pick({ hw });
    assert.equal(r.pdRouter, "vllm", hw);
    assert.equal(r.kvConnector.selected, "nixl", hw);
    assert.equal(pdConnectorUnavailableReason(pd.connectors[r.kvConnector.selected],
      taxonomy.hardware_profiles[hw], r.pdRouter), null, hw);
  }
});

test("each role renders its connector's config and env", () => {
  const r = resolve(strategies);
  for (const [role, kvRole, port] of [["prefill", "kv_producer", "5557"], ["decode", "kv_consumer", "5558"]]) {
    assert.deepEqual(JSON.parse(flag(r[role].argv, "--kv-transfer-config")),
      { kv_connector: "NixlConnector", kv_role: kvRole, kv_load_failure_policy: "fail" });
    assert.equal(r[role].env.VLLM_NIXL_SIDE_CHANNEL_PORT, port);
  }
});

test("the Mooncake store wraps whichever transfer connector is selected", () => {
  // A second connector made the default stands in for Mooncake / MoRI-IO.
  const other = {
    default: true,
    prefill: { config: { kv_connector: "OtherConnector", kv_role: "kv_producer" }, env: { OTHER_PORT: "1" } },
    decode: { config: { kv_connector: "OtherConnector", kv_role: "kv_consumer" } },
  };
  const strats = { ...strategies, pd_cluster: { ...strategies.pd_cluster, connectors: { nixl: { ...strategies.pd_cluster.connectors.nixl, default: false }, other } } };
  const plain = resolve(strats);
  assert.equal(JSON.parse(flag(plain.prefill.argv, "--kv-transfer-config")).kv_connector, "OtherConnector");
  assert.equal(plain.prefill.env.OTHER_PORT, "1");
  assert.equal(plain.prefill.env.VLLM_NIXL_SIDE_CHANNEL_PORT, undefined);

  const stored = resolve(strats, "kv_store_distributed_mooncake");
  for (const role of ["prefill", "decode"]) {
    const cfg = JSON.parse(flag(stored[role].argv, "--kv-transfer-config"));
    assert.equal(cfg.kv_connector, "MultiConnector");
    assert.deepEqual(cfg.kv_connector_extra_config.connectors.map((c) => c.kv_connector), ["OtherConnector", "MooncakeStoreConnector"]);
    assert.equal(stored[role].argv.filter((t) => t === "--kv-transfer-config").length, 1);
  }
});

test("Mooncake: producer/consumer workers, bootstrap port on prefill, mooncake router with bootstrap endpoints", () => {
  const r = pick({ connector: "mooncake" });
  assert.equal(r.kvConnector.selected, "mooncake");
  assert.equal(r.kvConnector.unavailableReason, null);
  assert.deepEqual([kvCfg(r, "prefill").kv_connector, kvCfg(r, "prefill").kv_role, kvCfg(r, "decode").kv_role],
    ["MooncakeConnector", "kv_producer", "kv_consumer"]);
  assert.equal(r.prefill.env.VLLM_MOONCAKE_BOOTSTRAP_PORT, "8998");
  assert.equal(r.prefill.env.VLLM_NIXL_SIDE_CHANNEL_PORT, undefined);
  assert.match(r.router.command, /--kv-connector mooncake/);
  assert.match(r.router.command, /--prefill http:\/\/\$PREFILL_NODE_1:8001 8998 \\/);
  assert.match(r.router.command, /--decode http:\/\/\$DECODE_NODE_1:8002 \\/);
  assert.deepEqual(r.kvConnector.install.map((s) => s.command), ["uv pip install mooncake-transfer-engine-cuda13"]);
});

test("Mooncake on ROCm: same workers and router, the ROCm transfer engine wheel", () => {
  const r = pick({ hw: "mi355x", connector: "mooncake" });
  assert.equal(r.kvConnector.selected, "mooncake");
  assert.equal(r.kvConnector.unavailableReason, null);
  assert.equal(r.prefill.env.VLLM_MOONCAKE_BOOTSTRAP_PORT, "8998");
  assert.match(r.router.command, /--kv-connector mooncake/);
  assert.deepEqual(r.kvConnector.install.map((s) => s.command), ["uv pip install mooncake-transfer-engine-rocm"]);
});

for (const topology of ["distributed", "centralized"]) {
  test(`Mooncake PD and the ${topology} store use the same ROCm package`, () => {
    const r = pick({ hw: "mi355x", connector: "mooncake", kv: `kv_store_${topology}_mooncake` });
    assert.deepEqual(r.kvConnector.install.map((s) => s.command), ["uv pip install mooncake-transfer-engine-rocm"]);
    assert.equal(r.mooncake.install, "uv pip install 'mooncake-transfer-engine-rocm>=0.3.10'");
    for (const role of ["prefill", "decode"]) {
      assert.deepEqual(kvCfg(r, role).kv_connector_extra_config.connectors.map((c) => c.kv_connector),
        ["MooncakeConnector", "MooncakeStoreConnector"]);
    }
  });
}

test("MoRI-IO: workers register with the router, which discovers them; addresses stay shell-expandable", () => {
  const r = pick({ hw: "mi355x", connector: "moriio" });
  assert.equal(r.kvConnector.selected, "moriio");
  for (const [role, port] of [["prefill", "8001"], ["decode", "8002"]]) {
    const extra = kvCfg(r, role).kv_connector_extra_config;
    assert.equal(kvCfg(r, role).kv_connector, "MoRIIOConnector");
    assert.equal(extra.proxy_ip, "$ROUTER_HOST");
    assert.equal(extra.http_port, port, "{port} resolves to the role's served port");
    // The rendered command splices the placeholder out of the single quotes.
    assert.ok(r[role].command.includes(`"proxy_ip":"'"$ROUTER_HOST"'"`), r[role].command);
  }
  assert.notEqual(kvCfg(r, "prefill").kv_connector_extra_config.handshake_port, kvCfg(r, "decode").kv_connector_extra_config.handshake_port);
  assert.match(r.router.command, /--kv-connector moriio \\\n\s+--vllm-discovery-address 0\.0\.0\.0:36367/);
  assert.doesNotMatch(r.router.command, /--prefill|--decode/);
  assert.equal(r.kvConnector.docker.host_network, true);
  assert.deepEqual(r.kvConnector.install.map((s) => s.command), ["uv pip install amd_mori"]);
});

test("a connector the hardware or router can't run falls back to NIXL with the reason", () => {
  const amdOnly = pick({ hw: "gb300", connector: "moriio" });
  assert.equal(amdOnly.kvConnector.selected, "nixl");
  assert.match(amdOnly.kvConnector.unavailableReason, /AMD/);
  const dynamo = pick({ connector: "mooncake", router: "dynamo" });
  assert.equal(dynamo.kvConnector.selected, "nixl");
  assert.match(dynamo.kvConnector.unavailableReason, /vLLM Router/);
});

test("Simple CPU offload composes on prefill only, around the selected connector", () => {
  const r = pick({ hw: "mi355x", connector: "moriio", kv: "simple" });
  assert.deepEqual(kvCfg(r, "prefill").kv_connector_extra_config.connectors.map((c) => c.kv_connector),
    ["MoRIIOConnector", "SimpleCPUOffloadConnector"]);
  assert.equal(kvCfg(r, "decode").kv_connector, "MoRIIOConnector");
  // The tier's child still has its {port} resolved.
  assert.equal(kvCfg(r, "prefill").kv_connector_extra_config.connectors[0].kv_connector_extra_config.http_port, "8001");
  // LMCache has no `pd.roles`, so it never reaches the PD commands.
  assert.equal(kvCfg(pick({ kv: "lmcache" }), "prefill").kv_connector, "NixlConnector");
});

test("json_args addresses a MultiConnector child by connector name", () => {
  const multi = JSON.stringify({ kv_connector: "MultiConnector", kv_role: "kv_both", kv_connector_extra_config: { connectors: [
    { kv_connector: "MoRIIOConnector", kv_role: "kv_producer", kv_connector_extra_config: { read_mode: false, notify_port: "1" } },
    { kv_connector: "SimpleCPUOffloadConnector", kv_role: "kv_both", kv_connector_extra_config: { cpu_bytes_to_use_per_rank: 1, lazy_offload: false } },
  ] } });
  const [, out] = applyPresetArgOps(["--kv-transfer-config", multi], { json_args: { "--kv-transfer-config": {
    MoRIIOConnector: { kv_connector_extra_config: { read_mode: true, notify_port: null } },
    SimpleCPUOffloadConnector: { kv_connector_extra_config: { cpu_bytes_to_use_per_rank: null, cpu_bytes_to_use: 9 } },
  } } });
  const [mori, cpu] = JSON.parse(out).kv_connector_extra_config.connectors;
  assert.deepEqual(mori.kv_connector_extra_config, { read_mode: true });
  assert.deepEqual(cpu.kv_connector_extra_config, { lazy_offload: false, cpu_bytes_to_use: 9 });
  // On a plain config the name matches the value itself.
  const [, plain] = applyPresetArgOps(["--kv-transfer-config", '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'],
    { json_args: { "--kv-transfer-config": { NixlConnector: { kv_connector_extra_config: { num_threads: 4 } } } } });
  assert.equal(JSON.parse(plain).kv_connector_extra_config.num_threads, 4);
  assert.throws(() => applyPresetArgOps(["--kv-transfer-config", multi], { json_args: { "--kv-transfer-config": { MooncakeConnector: { x: 1 } } } }), /has no MooncakeConnector/);
});

test("a connector edit is skipped and recorded when a collector is passed", () => {
  const nixl = '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}';
  const edit = { "--kv-transfer-config": { MooncakeStoreConnector: { x: 1 }, NixlConnector: { kv_load_failure_policy: "recompute" } } };
  const missing = new Set();
  const [, out] = applyPresetArgOps(["--kv-transfer-config", nixl], { json_args: edit }, undefined, missing);
  // The connector that is there still takes its edit.
  assert.deepEqual(JSON.parse(out), { kv_connector: "NixlConnector", kv_role: "kv_producer", kv_load_failure_policy: "recompute" });
  assert.deepEqual([...missing], ["json_args: --kv-transfer-config has no MooncakeStoreConnector"]);
  // No collector: still an error.
  assert.throws(() => applyPresetArgOps(["--kv-transfer-config", nixl], { json_args: edit }), /has no MooncakeStoreConnector/);
  // An absent flag isn't added just to hold skipped connector edits.
  const absent = new Set();
  assert.deepEqual(applyPresetArgOps(["--port", "8000"], { json_args: { "--kv-transfer-config": { MooncakeStoreConnector: { x: 1 } } } }, undefined, absent), ["--port", "8000"]);
  assert.equal(absent.size, 1);
});

test("a preset's Mooncake-store edit waits for its KV Offload pick instead of breaking the command", () => {
  // Kimi-K3.1-Pro's GB300 PD lanes: select.kv_offload turns the store on, and
  // json_args tunes its MooncakeStoreConnector. The builder renders the preset
  // before it applies `select`, and the reader may switch KV Offload off.
  const lane = { ...recipe, presets: { lane: {
    label: "lane", hardware: "gb300", strategy: "pd_cluster",
    select: { kv_offload: "kv_store_distributed_mooncake" },
    json_args: { "--kv-transfer-config": { MooncakeStoreConnector: { kv_load_failure_policy: "recompute" } } },
  } } };
  const run = (kv) => resolveCommand(lane, "default", "pd_cluster", "gb300", [], strategies, taxonomy, [], 1, pools, {}, kv,
    null, undefined, null, "http", null, "lane", undefined, null);

  const off = run(null);
  assert.equal(off.preset.selected, "lane");
  assert.deepEqual(off.preset.select, { kv_offload: "kv_store_distributed_mooncake" });
  assert.deepEqual(off.presetWarnings, ["json_args: --kv-transfer-config has no MooncakeStoreConnector"]);
  for (const role of ["prefill", "decode"]) assert.equal(kvCfg(off, role).kv_connector, "NixlConnector");

  const on = run("kv_store_distributed_mooncake");
  assert.equal(on.presetWarnings, undefined);
  for (const role of ["prefill", "decode"]) {
    const store = kvCfg(on, role).kv_connector_extra_config.connectors.find((c) => c.kv_connector === "MooncakeStoreConnector");
    assert.equal(store.kv_load_failure_policy, "recompute", role);
  }

  // The build renders presets with their own `select`; a lane whose `select`
  // doesn't add the connector it edits still fails there.
  assert.doesNotThrow(() => renderCommand(lane, "default", "pd_cluster", "gb300", 1, [], strategies, taxonomy, pools, null, "lane", undefined, true));
  const noSelect = { ...lane, presets: { lane: { ...lane.presets.lane, select: undefined } } };
  assert.throws(() => renderCommand(noSelect, "default", "pd_cluster", "gb300", 1, [], strategies, taxonomy, pools, null, "lane", undefined, true),
    /Invalid preset lane .*has no MooncakeStoreConnector/);
});

test("select.pd_connector is validated against the connector's hardware and router", () => {
  const errs = (hardware, select) => validatePresets({ ...recipe, presets: { a: { label: "a", hardware, strategy: "pd_cluster", select } } },
    taxonomy, ["pd_cluster", "single_node_tp"], [], strategies.pd_cluster.connectors);
  assert.deepEqual(errs("mi355x", { pd_connector: "moriio" }), []);
  assert.ok(errs("gb300", { pd_connector: "moriio" }).some((e) => /doesn't run on gb300/.test(e)));
  assert.ok(errs("gb300", { pd_connector: "mooncake", pd_router: "dynamo" }).some((e) => /behind pd_router dynamo/.test(e)));
  assert.ok(errs("gb300", { pd_connector: "nope" }).some((e) => /unknown connector/.test(e)));
});

test("RDMA connectors add host networking and locked memory to the worker containers", () => {
  const r = pick({ connector: "mooncake" });
  const meta = computeDockerMeta(recipe, recipe.variants.default, taxonomy.hardware_profiles.gb300, "gb300");
  const { docker } = r.kvConnector;
  const cmd = buildDockerRun({ command: r.prefill.command, env: r.prefill.env, image: meta.image, gpuFlags: meta.gpuFlags, hostNetwork: docker.host_network, extraFlags: docker.flags });
  assert.match(cmd, /--network host/);
  assert.match(cmd, /--ulimit memlock=-1/);
  const argv = buildDockerArgv({ argv: r.prefill.argv, env: r.prefill.env, meta, hostNetwork: docker.host_network, extraFlags: docker.flags });
  assert.ok(argv.includes("memlock=-1") && argv.includes("host") && !argv.includes("-p"));
});

test("a role override that pins another connector keeps it, and the pick falls back with the reason", () => {
  const pinned = { ...recipe, strategy_overrides: { ...recipe.strategy_overrides, pd_cluster: { ...recipe.strategy_overrides?.pd_cluster,
    prefill: { ...recipe.strategy_overrides?.pd_cluster?.prefill, hardware_overrides: { mi355x: { extra_args: ["--kv-transfer-config", '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'] } } } } } };
  const r = resolveCommand(pinned, "default", "pd_cluster", "mi355x", [], strategies, taxonomy, [], 1, pools, {}, null, null, undefined, null, "http", null, undefined, undefined, "moriio");
  assert.equal(r.kvConnector.selected, "nixl");
  assert.match(r.kvConnector.unavailableReason, /prefill command .* sets its own --kv-transfer-config/);
  assert.doesNotMatch(r.router.command, /moriio/);
});

test("a pool's tp takes a hardware-keyed map, read by the commands and the router alike", () => {
  const keyedTp = { ...recipe, compatible_strategies: [...recipe.compatible_strategies, "multi_node_dep", "pd_cluster"], strategy_overrides: { ...recipe.strategy_overrides, pd_cluster: {
    decode: { parallelism: "dep", tp: { default: 1, b200: 4 } } } } };
  const depPools = { prefill: { nodes: 1 }, decode: { nodes: 2, parallelism: "dep" } };
  const on = (hw) => resolveCommand(keyedTp, "default", "pd_cluster", hw, [], strategies, taxonomy, [], 1, depPools, {});
  const b200 = on("b200");
  assert.equal(flag(b200.decode.argv, "--tensor-parallel-size"), "4");
  assert.equal(flag(b200.decode.argv, "--data-parallel-size"), "4");
  assert.equal(flag(b200.decode.argv, "--data-parallel-size-local"), "2");
  const b300 = on("b300");
  assert.equal(flag(b300.decode.argv, "--tensor-parallel-size"), "1");
  assert.equal(flag(b300.decode.argv, "--data-parallel-size"), "16");
  assert.equal(flag(b300.decode.argv, "--data-parallel-size-local"), "8");
  assert.match(b200.router.command, /--intra-node-data-parallel-size 2/);
  assert.match(b300.router.command, /--intra-node-data-parallel-size 8/);
});

const ascend = (r, rank = 0, connector = "mooncake_ascend", strats = strategies, features = [], pools = ascendPdPools(rank), kv = null) =>
  resolveCommand(r, "default", "pd_cluster", "ascend_950dt", features, strats, taxonomy, [], 1,
    pools, {}, kv, null, "python", "ascend", "http", null, "ascend_pd", undefined, connector);

test("Ascend catalog defaults survive absent overrides and reject invalid final configs", () => {
  const defaults = ascend(ascendPdRecipe());
  for (const role of ["prefill", "decode"]) assert.equal(kvCfg(defaults, role).kv_connector, "MooncakeConnectorV2");
  for (const value of ["not-json", "null", "[]", "42", "{}", '{"kv_connector":""}', '{"kv_connector":3}']) {
    const fixture = ascendPdRecipe();
    fixture.presets.ascend_pd.roles.prefill.args = ["--kv-transfer-config", value];
    assert.throws(() => ascend(fixture),
      (error) => error instanceof RangeError && /^PD prefill:.*--kv-transfer-config/.test(error.message), value);
  }
  for (const kv of [null, "simple"]) {
    const fixture = ascendPdRecipe();
    fixture.presets.ascend_pd.roles.prefill.json_args = { "--kv-transfer-config": { MooncakeConnectorV2: { kv_connector: null } } };
    assert.throws(() => ascend(fixture, 0, "mooncake_ascend", strategies, [], ascendPdPools(), kv), RangeError);
  }
});

test("Ascend catalog configs use ordinary named preset edits for implementations and offload", () => {
  for (const name of ["MooncakeConnectorV1", "MooncakeConnectorV2", "MooncakeHybridConnector", "vendor.custom_v2"]) {
    for (const kv of [null, "simple"]) {
      const fixture = ascendPdRecipe();
      const preset = fixture.presets.ascend_pd;
      preset.json_args = { "--kv-transfer-config": { MooncakeConnectorV2: { kv_connector_extra_config: { order: "all" } } } };
      for (const role of ["prefill", "decode"]) {
        preset.roles[role].json_args["--kv-transfer-config"] = { MooncakeConnectorV2: {
          kv_connector: name, kv_port: null, kv_connector_extra_config: { order: "role", prefill: null },
        } };
      }
      if (kv) preset.roles.prefill.json_args["--kv-transfer-config"].SimpleCPUOffloadConnector = {
        kv_connector_extra_config: { cpu_bytes_to_use_per_rank: null, cpu_bytes_to_use: 9 },
      };
      const rendered = ascend(fixture, 0, "mooncake_ascend", strategies, [], ascendPdPools(), kv);
      assert.equal(rendered.kvConnector.selected, "mooncake_ascend");
      assert.equal(rendered.kvConnector.unavailableReason, null);
      for (const role of ["prefill", "decode"]) {
        const cfg = kvCfg(rendered, role);
        const transfer = kv && role === "prefill" ? cfg.kv_connector_extra_config.connectors[0] : cfg;
        assert.equal(transfer.kv_connector, name);
        assert.equal(transfer.kv_port, undefined);
        assert.deepEqual(transfer.kv_connector_extra_config, { order: "role", decode: { dp_size: 8, tp_size: 4, pp_size: 1 } });
        assert.equal(rendered[role].argv.filter((arg) => arg === "--kv-transfer-config").length, 1);
      }
      if (kv) {
        const cfg = kvCfg(rendered, "prefill");
        assert.equal(cfg.kv_connector, "MultiConnector");
        const cpu = cfg.kv_connector_extra_config.connectors[1];
        assert.equal(cpu.kv_connector, "SimpleCPUOffloadConnector");
        assert.deepEqual(cpu.kv_connector_extra_config, { lazy_offload: false, cpu_bytes_to_use: 9 });
      }
    }
  }
});

test("Ascend PD requires each selection's declaration in the active hardware and variant preset", () => {
  const cases = [
    { name: "no preset", edit: (r) => { r.presets = {}; } },
    { name: "no select", edit: (r) => { delete r.presets.ascend_pd.select; } },
    { name: "no router declaration", edit: (r) => { delete r.presets.ascend_pd.select.pd_router; } },
    { name: "no connector declaration", router: "ascend", edit: (r) => { delete r.presets.ascend_pd.select.pd_connector; } },
    { name: "Baseline", preset: "baseline" },
    { name: "another Huawei profile", hw: "ascend_910c" },
    { name: "declarations on non-Huawei hardware", hw: "h200", edit: (r) => { r.presets.ascend_pd.hardware = "h200"; } },
    { name: "another variant", variant: "other", edit: (r) => {
      r.variants.other = { ...r.variants.default };
      r.presets.ascend_pd.variants = ["default"];
    } },
  ];
  for (const { name, edit, hw = "ascend_950dt", variant = "default", preset = "ascend_pd", router = "vllm" } of cases) {
    const fixture = ascendPdRecipe();
    edit?.(fixture);
    const r = resolveCommand(fixture, variant, "pd_cluster", hw, [], strategies, taxonomy, [], 1,
      ascendPdPools(), {}, null, null, "python", "ascend", "http", null, preset, undefined, "mooncake_ascend");
    assert.equal(r.pdRouter, router, name);
    assert.equal(r.kvConnector.selected, "nixl", name);
    assert.equal(!!r.routerUnavailableReason, router !== "ascend", name);
    assert.ok(r.kvConnector.unavailableReason, name);
  }
});

test("Ascend PD uses the current point's inherited declarations, not another point's", () => {
  const fixture = ascendPdRecipe();
  delete fixture.presets.ascend_pd.select.pd_connector;
  fixture.presets.ascend_pd.points = {
    qualified: { default: true, select: { pd_connector: "mooncake_ascend" } },
    unconfigured: {},
    overridden: { select: { pd_router: "vllm", pd_connector: "mooncake_ascend" } },
  };
  for (const [point, router, connector] of [[undefined, "ascend", "mooncake_ascend"], ["qualified", "ascend", "mooncake_ascend"],
    ["unconfigured", "ascend", "nixl"], ["overridden", "vllm", "nixl"]]) {
    const r = resolveCommand(fixture, "default", "pd_cluster", "ascend_950dt", [], strategies, taxonomy, [], 1,
      ascendPdPools(), {}, null, null, "python", "ascend", "http", null, "ascend_pd", point, "mooncake_ascend");
    assert.equal(r.pdRouter, router, point);
    assert.equal(r.kvConnector.selected, connector, point);
  }
});

test("TP/TEP derives its width from the whole pool as PD grows from four to eight nodes", () => {
  const fixture = ascendPdRecipe();
  fixture.compatible_strategies.push("single_node_tep");
  // A TP hint retained from DEP must not pin a TP/TEP pool's width.
  fixture.presets.ascend_pd.roles.prefill.tp = 8;
  for (const parallelism of ["tp", "tep"]) {
    for (const nodes of [4, 8]) {
      const pools = { prefill: { nodes, rank: nodes - 1, parallelism }, decode: { nodes, rank: nodes - 1, parallelism: "dep" } };
      const r = ascend(fixture, nodes - 1, "mooncake_ascend", strategies, [], pools);
      assert.equal(r.prefill.tp, nodes * 2);
      assert.equal(r.prefill.tp * r.prefill.pp, r.prefill.poolGpus);
      assert.equal(flag(r.prefill.argv, "--tensor-parallel-size"), String(nodes * 2));
      assert.equal(flag(r.prefill.argv, "--node-rank"), String(nodes - 1));
      assert.equal(r.prefill.argv.includes("--enable-expert-parallel"), parallelism === "tep");
      assert.equal(r.decode.tp, 4);
      assert.equal(r.decode.dpLocal, 2);
      assert.equal(r.decode.dpSize, nodes * 2);
      assert.equal(flag(r.decode.argv, "--data-parallel-start-rank"), String((nodes - 1) * 2));
      assert.deepEqual(kvCfg(r, "decode").kv_connector_extra_config, {
        prefill: { dp_size: 1, tp_size: nodes * 2, pp_size: 4 },
        decode: { dp_size: nodes * 2, tp_size: 4, pp_size: 1 },
      });
      assert.equal(r.router.argv.slice(r.router.argv.indexOf("--decoder-ports") + 1).length, nodes * 2);
    }
  }
});

test("Ascend DEP uses native external DP modes with every rank and endpoint", () => {
  for (const [nodes, tp] of [[1, 8], [1, 4], [1, 2], [4, 8], [4, 4], [4, 2]]) {
    const fixture = ascendPdRecipe();
    fixture.presets.ascend_pd.roles.decode.tp = tp;
    const local = 8 / tp;
    for (let rank = 0; rank < nodes; rank++) {
      const pools = ascendPdPools(rank);
      pools.decode.nodes = nodes;
      const r = ascend(fixture, rank, "mooncake_ascend", strategies, [], pools);
      const argv = r.decode.argv;
      assert.equal(flag(argv, "--tensor-parallel-size"), String(tp));
      assert.equal(flag(argv, "--data-parallel-size-local"), String(local));
      assert.equal(flag(argv, "--data-parallel-size"), String(nodes * local));
      assert.ok(!argv.includes("--data-parallel-hybrid-lb"));
      assert.equal(argv.includes("--data-parallel-multi-port-external-lb"), local > 1);
      assert.equal(argv.includes("--data-parallel-external-lb"), local === 1 && nodes > 1);
      const rankFlag = local > 1 ? "--data-parallel-start-rank" : "--data-parallel-rank";
      if (nodes * local > 1) assert.equal(flag(argv, rankFlag), String(rank * local));
      else {
        assert.ok(!argv.includes("--data-parallel-rank") && !argv.includes("--data-parallel-start-rank"));
        assert.ok(argv.includes("--enable-expert-parallel"));
        const inconsistent = structuredClone(fixture);
        inconsistent.presets.ascend_pd.roles.decode.args = ["--data-parallel-external-lb"];
        assert.throws(() => ascend(inconsistent, rank, "mooncake_ascend", strategies, [], pools), RangeError);
      }
      assert.ok(!argv.includes(local > 1 ? "--data-parallel-rank" : "--data-parallel-start-rank"));
      assert.equal(flag(argv, "--data-parallel-address"), "$DECODE_NODE_1");
      assert.equal(r.decode.env.HCCL_IF_IP, `$DECODE_NODE_${rank + 1}`);
      assert.equal(flag(r.prefill.argv, "--tensor-parallel-size"), "8");
      assert.equal(flag(r.prefill.argv, "--pipeline-parallel-size"), "4");
      assert.equal(flag(r.prefill.argv, "--nnodes"), "4");
      assert.equal(flag(r.prefill.argv, "--node-rank"), String(rank));
      assert.equal(flag(r.prefill.argv, "--master-addr"), "$PREFILL_NODE_1");
      assert.equal(r.prefill.argv.includes("--headless"), rank > 0);
      assert.equal(r.prefill.env.VLLM_HOST_IP, `$PREFILL_NODE_${rank + 1}`);
      // Only the TP/PP serving head is an HTTP backend; every external DP
      // rank is one, including those sharing a physical decode node.
      assert.equal(r.router.argv.filter((arg) => arg === "$PREFILL_NODE_1").length, 1);
      for (let node = 1; node <= nodes; node++) {
        assert.equal(r.router.argv.filter((arg) => arg === `$DECODE_NODE_${node}`).length, local);
      }
      const ports = r.router.argv.slice(r.router.argv.indexOf("--decoder-ports") + 1);
      assert.deepEqual(ports, Array.from({ length: nodes }, () => Array.from({ length: local }, (_, i) => String(8002 + i))).flat());
      assert.equal(kvCfg(r, "decode").kv_connector_extra_config.decode.dp_size, nodes * local);
      assert.doesNotMatch(r.router.command, /launch_online_dp|run_dp_template/);
    }
  }
});

// Render the preset's own node counts and point, as the JSON API build does.
function renderAscendPreset(fixture, point) {
  const hw = fixture.presets.ascend_pd.hardware;
  const nodes = pickPdNodes(taxonomy.hardware_profiles[hw], fixture.variants.default, fixture, strategies, hw, "ascend_pd", point, "default");
  return renderCommand(fixture, "default", "pd_cluster", hw, 1, [], strategies, taxonomy, nodes, null, "ascend_pd", point, true);
}

test("3P1D routes all four TP2 workers on one host with instance-specific ports, masks and IDs", () => {
  const fixture = placedAscendPdRecipe();
  const r = renderAscendPreset(fixture, "single");
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$HOST_A3", "$HOST_A3", "$HOST_A3", "--prefiller-ports", "8081", "8082", "8083",
    "--decoder-hosts", "$HOST_A3", "--decoder-ports", "8088",
  ]);
  for (const [i, instance] of [...r.prefill.instances, ...r.decode.instances].entries()) {
    const [node] = instance.node_commands;
    const cfg = JSON.parse(flag(node.argv, "--kv-transfer-config"));
    assert.equal(cfg.engine_id, ["0", "1", "2", "7"][i]);
    assert.equal(Number(cfg.kv_port), [58010, 58020, 58030, 58080][i]);
    assert.equal(flag(node.argv, "--port"), ["8081", "8082", "8083", "8088"][i]);
    assert.equal(flag(node.argv, "--tensor-parallel-size"), "2");
    assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, [8 + i * 2, 9 + i * 2].join(","));
    assert.ok(!node.argv.includes("--device-ids"));
    assert.equal(node.env.VLLM_HOST_IP, "$HOST_A3");
  }
});

test("placed instances reserve the transfer child's ports when KV offload wraps Mooncake", () => {
  const fixture = placedAscendPdRecipe();
  const query = new URLSearchParams({ hardware: "ascend_910c", strategy: "pd_cluster", preset: "ascend_pd",
    point: "single", kv_offload: "simple" });
  const { rendering } = resolveSelection(fixture, query, strategies, taxonomy);
  for (const [i, worker] of rendering.prefill.instances.entries()) {
    const cfg = JSON.parse(flag(worker.node_commands[0].argv, "--kv-transfer-config"));
    const [transfer] = cfg.kv_connector_extra_config.connectors;
    assert.equal(transfer.kv_connector, "MooncakeConnectorV2");
    assert.equal(Number(transfer.kv_port), [58010, 58020, 58030][i]);
  }
  const preset = fixture.presets.ascend_pd;
  preset.select.kv_offload = "simple";
  preset.roles.decode.instances[0].args = ["--port", "58032"];
  assert.throws(() => renderAscendPreset(fixture, "single"), /prefill.*2.*scheduler.*58032.*decode.*overlap/);
});

function twoHostFixture() {
  const fixture = placedAscendPdRecipe();
  const preset = fixture.presets.ascend_pd;
  delete preset.points;
  for (const [role, devices] of [["prefill", [0, 1]], ["decode", [2, 3, 4, 5]]]) {
    const cfg = preset.roles[role];
    delete cfg.nodes;
    cfg.tp = devices.length;
    cfg.instances = ["a", "b"].map((host) => ({
      ...structuredClone(cfg.instances[0]), host, devices: [...devices], engine_id: role + host,
    }));
  }
  return fixture;
}

test("each host runs 1P1D with the same ports and local IDs but different TP per role", () => {
  const fixture = twoHostFixture();
  const { prefill } = fixture.presets.ascend_pd.roles;
  prefill.instances[1].devices.reverse();
  prefill.env.PEER = "http://$DECODE_NODE_1:8088";
  prefill.instances[1].json_args["--kv-transfer-config"].kv_connector_extra_config = { local: "${PREFILL_NODE_1}:8222" };
  const r = renderAscendPreset(fixture);
  assert.deepEqual(r.pd_placement, { hosts: ["a", "b"], instance_count: 4, device_count: 12 });
  assert.equal(r.node_count, 2);
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$HOST_A", "$HOST_B", "--prefiller-ports", "8081", "8081",
    "--decoder-hosts", "$HOST_A", "$HOST_B", "--decoder-ports", "8088", "8088",
  ]);
  const node = r.prefill.instances[1].node_commands[0];
  assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, "1,0");
  assert.equal(node.env.PEER, "http://$HOST_A:8088");
  assert.equal(node.env.HCCL_IF_IP, "$HOST_B");
  for (const command of [node.command, node.docker_command]) assert.ok(command.includes('"${HOST_B}"'));
  for (const role of ["prefill", "decode"]) {
    const cfg = kvCfg(r, role).kv_connector_extra_config;
    assert.equal(cfg.prefill.tp_size, 2);
    assert.equal(cfg.decode.tp_size, 4);
    assert.equal(r[role].nodes, 1);
    assert.equal(r[role].poolGpus, role === "prefill" ? 2 : 4);
  }
});

test("placed workers report the same PP, PCP and inferred DP widths in launch flags and Mooncake", () => {
  const fixture = placedAscendPdRecipe();
  const { prefill, decode } = fixture.presets.ascend_pd.roles;
  Object.assign(prefill, { parallelism: "dep", tp: 1, pcp: 2 });
  Object.assign(decode, { tp: 1, pp: 2 });
  const render = () => renderAscendPreset(fixture, "single");
  const r = render();
  for (const { node_commands: [node] } of r.prefill.instances) {
    assert.equal(flag(node.argv, "--prefill-context-parallel-size"), "2");
    assert.equal(flag(node.argv, "--data-parallel-size"), "1");
    assert.ok(!node.docker_argv.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
  }
  assert.equal(flag(r.decode.argv, "--pipeline-parallel-size"), "2");
  for (const role of ["prefill", "decode"]) {
    const extra = kvCfg(r, role).kv_connector_extra_config;
    assert.equal(extra.prefill.pcp_size, 2);
    assert.equal(extra.prefill.dp_size, 1);
    assert.equal(extra.decode.pp_size, 2);
  }
  decode.json_args = { "--kv-transfer-config": { kv_connector_extra_config: { prefill: { pcp_size: 4 } } } };
  assert.throws(render, /prefill pcp_size must match/);
});

test("placement validation includes unselected workers, final CLI aliases and derived KV listeners", () => {
  for (const [change, error] of [
    [(p, d) => { d.devices[0] = 1; }, /b.*device 1.*prefill.*1.*decode.*1/],
    [(p, d) => { d.args = ["--port=8081"]; }, /b.*prefill.*1.*HTTP.*8081.*decode.*1.*overlap/],
    [(p, d) => { d.args = ["--port=8e3"]; }, /b.*decode.*1.*invalid HTTP/],
    [(p) => { p.args.push("--data-parallel-supervisor-port=65536"); }, /b.*prefill.*1.*supervisor-port/],
    [(p) => { p.json_args["--kv-transfer-config"].kv_connector_extra_config = { use_layerwise: true }; }, /matching transfer connectors/],
    [(p, d) => { d.args = ["--port", "58012"]; }, /b.*prefill.*scheduler.*58012.*decode.*overlap/],
    [(p) => { p.json_args["--kv-transfer-config"].MooncakeConnectorV2.kv_port = "65534"; }, /b.*prefill.*scheduler.*65535/],
    [(p) => { p.devices[0] = 16; }, /b.*prefill.*1.*invalid device ID 16/],
    [(p) => { p.args.push("--device_ids=0,1"); }, /remove --device-ids/],
    [(p) => { p.env = { PEER: "$DECODE_NODE_3" }; }, /unknown instance host/],
    [(p, d, roles) => { roles.prefill.tp = 1; }, /TP.*devices per instance/],
    [(p, d, roles) => { roles.decode.env.ASCEND_RT_VISIBLE_DEVICES = "0,1"; }, /conflicts.*device mask/],
  ]) {
    const fixture = twoHostFixture();
    const roles = fixture.presets.ascend_pd.roles;
    change(roles.prefill.instances[1], roles.decode.instances[1], roles);
    assert.throws(() => renderAscendPreset(fixture), error);
  }
});

test("only external multi-port DP reserves one HTTP range, TCP handshake and supervisor per instance", () => {
  const fixture = placedDpAscendPdRecipe();
  const preset = fixture.presets.ascend_pd;
  const [d0, d1] = preset.points.two_decode.roles.decode.instances;
  const render = () => renderAscendPreset(fixture, "two_decode");
  d1.args = ["--port", "8210", "-dpp", "13345"];
  assert.doesNotThrow(render); // all engines local to one frontend use IPC
  preset.roles.decode.data_parallel_lb = "external";
  assert.throws(render, /a3.*DP RPC.*13345.*DP RPC.*overlap/);
  d1.args = ["--port", "8210"];
  assert.throws(render, /a3.*set --data-parallel-rpc-port.*decode.*1/);
  d1.args.push("--data_parallel_rpc_port=13445");
  assert.throws(render, /DP supervisor.*9256.*DP supervisor.*overlap/);
  d1.args.push("--data_parallel_supervisor_port=9257");
  assert.deepEqual(render().router.argv.slice(-4), ["8200", "8201", "8210", "8211"]);
  d0.args[1] = "8209";
  assert.throws(render, /HTTP.*8209.*8210.*HTTP.*overlap/);
  d0.args[1] = "9257";
  assert.throws(render, /HTTP.*9257.*DP supervisor.*overlap/);
});

test("shared A3 PD uses one host, two eight-NPU pools and four external decode endpoints", () => {
  const r = renderAscendPreset(sharedAscendPdRecipe());
  assert.equal(r.shared_node, true);
  assert.equal(r.node_count, 1);
  assert.equal(flag(r.prefill.argv, "--tensor-parallel-size"), "2");
  assert.equal(flag(r.prefill.argv, "--pipeline-parallel-size"), "4");
  assert.equal(flag(r.decode.argv, "--data-parallel-size-local"), "4");
  assert.ok(r.decode.argv.includes("--data-parallel-multi-port-external-lb"));
  assert.equal(flag(r.decode.argv, "--data-parallel-address"), "$PD_WORKER_HOST");
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$PD_WORKER_HOST", "--prefiller-ports", "8001",
    "--decoder-hosts", ...Array(4).fill("$PD_WORKER_HOST"), "--decoder-ports", "8002", "8003", "8004", "8005",
  ]);
  for (const [name, start] of [["prefill", 0], ["decode", 8]]) {
    const role = r[name];
    const devices = Array.from({ length: 8 }, (_, i) => start + i);
    const mounts = devices.map((id) => `/dev/davinci${id}`);
    assert.deepEqual(role.devices, devices);
    assert.equal(role.env.ASCEND_RT_VISIBLE_DEVICES, devices.join(","));
    assert.equal(role.env.HCCL_IF_IP, "$PD_WORKER_HOST");
    assert.equal(role.node_commands.length, 1);
    assert.deepEqual(role.docker_argv.filter((arg) => /^\/dev\/davinci\d+$/.test(arg)), mounts);
    assert.deepEqual([...role.docker_command.matchAll(/--device (\/dev\/davinci\d+)\b/g)].map((m) => m[1]), mounts);
    assert.deepEqual(kvCfg(r, name).kv_connector_extra_config, {
      prefill: { dp_size: 1, tp_size: 2, pp_size: 4 }, decode: { dp_size: 4, tp_size: 2, pp_size: 1 },
    });
  }
});

test("shared 950DT internal DEP uses four devices and one HTTP endpoint per role", () => {
  const r = renderAscendPreset(sharedAscendPdRecipe("ascend_950dt"));
  for (const [name, ids, rpc] of [["prefill", "0,1,2,3", "13388"], ["decode", "4,5,6,7", "13389"]]) {
    const role = r[name];
    assert.equal(role.env.ASCEND_RT_VISIBLE_DEVICES, ids);
    assert.equal(flag(role.argv, "--tensor-parallel-size"), "2");
    assert.equal(flag(role.argv, "--data-parallel-size"), "2");
    assert.equal(flag(role.argv, "--data-parallel-rpc-port"), rpc);
    assert.doesNotMatch(role.command, /--data-parallel-([\w-]+-lb|start-rank)\b/);
  }
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$PD_WORKER_HOST", "--prefiller-ports", "8088",
    "--decoder-hosts", "$PD_WORKER_HOST", "--decoder-ports", "8092",
  ]);
});

test("shared Ascend PCP external DEP sizes local ranks from the prefill half", () => {
  const fixture = sharedAscendPdRecipe();
  Object.assign(fixture.presets.ascend_pd.roles.prefill, { parallelism: "dep", tp: 1, pcp: 4, pp: 1,
    args: ["--port", "8100"] });
  const { prefill, router } = renderAscendPreset(fixture);
  assert.equal(flag(prefill.argv, "--prefill-context-parallel-size"), "4");
  assert.equal(flag(prefill.argv, "--data-parallel-size-local"), "2");
  assert.ok(prefill.docker_argv.includes("ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7"));
  assert.ok(!prefill.docker_argv.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
  const start = router.argv.indexOf("--prefiller-ports") + 1;
  assert.deepEqual(router.argv.slice(start, start + 2), ["8100", "8101"]);
});

test("shared PD rejects overlapping rank ports and conflicting recipe device masks", () => {
  const fixture = sharedAscendPdRecipe();
  const { prefill, decode } = fixture.presets.ascend_pd.roles;
  Object.assign(prefill, { parallelism: "dep", pp: 1, tp: 2, args: ["--port", "8110"] });
  decode.args = ["--port", "8113"];
  assert.throws(() => renderAscendPreset(fixture), /prefill HTTP.*8110.*8113.*decode HTTP.*8113.*overlap/i);
  decode.args = ["--port", "8114"];
  decode.env.ASCEND_RT_VISIBLE_DEVICES = "0,1,2,3,4,5,6,7";
  assert.throws(() => renderAscendPreset(fixture), /decode.*ASCEND_RT_VISIBLE_DEVICES.*shared_node/);
  decode.env.ASCEND_RT_VISIBLE_DEVICES = "8,9,10,11,12,13,14,15";
  assert.doesNotThrow(() => renderAscendPreset(fixture));
});

test("one editable shared worker host expands in connector JSON independently of dedicated hosts", () => {
  const fixture = sharedAscendPdRecipe();
  fixture.presets.ascend_pd.roles.decode.json_args["--kv-transfer-config"] = { kv_ip: "${DECODE_NODE_1}" };
  const shared = renderAscendPreset(fixture);
  const savedHosts = { PREFILL_NODE_1: "192.0.2.10", DECODE_NODE_1: "192.0.2.11" };
  assert.equal(kvCfg(shared, "decode").kv_ip, "$PD_WORKER_HOST");
  assert.ok(shared.decode.command.includes(`"kv_ip":"'"$PD_WORKER_HOST"'"`));
  const hosts = detectPlaceholdersAll(shared.router.command, shared.decode.command, ...Object.values(shared.prefill.env))
    .map(({ name }) => name).filter((name) => name === "PD_WORKER_HOST" || /^(?:PREFILL|DECODE)_NODE_/.test(name));
  assert.deepEqual(hosts, ["PD_WORKER_HOST"]);
  assert.equal(substitute(shared.router.command, savedHosts), shared.router.command);
  assert.ok(substitute(shared.router.command, { ...savedHosts, PD_WORKER_HOST: "192.0.2.12" }).includes("192.0.2.12"));
});

test("shared Ascend pull reserves the producer scheduler ports after the worker ranks", () => {
  const recipe = sharedAscendPdRecipe();
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  // A3 Prefill is TP2 × PP4 × DP1. Both roles may use the same base: only
  // the producer binds its scheduler, at 36000 + 8. Decode serves four HTTP ports.
  decode.json_args["--kv-transfer-config"] = { kv_port: 36000 };
  decode.args = ["--port", "36003"];
  const shared = renderAscendPreset(recipe);
  for (const role of ["prefill", "decode"]) assert.equal(Number(kvCfg(shared, role).kv_port), 36000);
  decode.args = ["--port", "36008"];
  assert.throws(() => renderAscendPreset(recipe), /decode HTTP.*prefill MooncakeConnectorV2 scheduler.*36008.*overlap/);

  // KVTransferConfig supplies 14579 if the final preset edit removes kv_port.
  prefill.json_args["--kv-transfer-config"] = { kv_port: null };
  decode.args = ["--port", "14587"];
  assert.throws(() => renderAscendPreset(recipe), /scheduler ports 14587.*overlap/);
  recipe.presets.ascend_pd.shared_node = false;
  prefill.nodes = decode.nodes = 1;
  assert.doesNotThrow(() => renderAscendPreset(recipe));
});

test("shared Mooncake pull checks every DP scheduler and the final port against 65535", () => {
  const recipe = sharedAscendPdRecipe("ascend_950dt");
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  // Four workers, two DP schedulers. Decode's RPC listener hits the second one.
  prefill.json_args["--kv-transfer-config"] = { kv_connector: "MooncakePullConnector", kv_port: 65530 };
  assert.doesNotThrow(() => renderAscendPreset(recipe));
  decode.args = ["--port", "8092", "--data-parallel-rpc-port", "65535"];
  assert.throws(() => renderAscendPreset(recipe), /prefill MooncakePullConnector scheduler ports 65534–65535.*decode DP RPC.*overlap/);
  prefill.json_args["--kv-transfer-config"].kv_port = 65531;
  assert.throws(() => renderAscendPreset(recipe), /MooncakePullConnector scheduler ports must fit/);
});

test("a shared Ascend pull uses its child KV role independently of the outer wrapper", () => {
  const recipe = sharedAscendPdRecipe();
  const { prefill } = recipe.presets.ascend_pd.roles;
  for (const kv_role of [undefined, "kv_both"]) {
    prefill.args = ["--kv-transfer-config", JSON.stringify({ kv_connector: "MultiConnector", kv_role: "kv_producer",
      kv_connector_extra_config: { connectors: [{ kv_connector: "MooncakeConnectorV2", kv_role }] } })];
    assert.throws(() => renderAscendPreset(recipe), /prefill MooncakeConnectorV2 requires kv_role/);
  }
});

test("shared Mooncake V1 and Hybrid bind producer worker ports, including inside MultiConnector", () => {
  const recipe = sharedAscendPdRecipe();
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  for (const name of ["MooncakeConnectorV1", "MooncakeHybridConnector"]) {
    const transfer = { kv_connector: name, kv_role: "kv_producer", kv_port: 36000 };
    prefill.args = ["--kv-transfer-config", JSON.stringify({ kv_connector: "MultiConnector", kv_role: "kv_both",
      kv_connector_extra_config: { connectors: [{ kv_connector: "SimpleCPUOffloadConnector", kv_role: "kv_both" }, transfer] } })];
    decode.args = ["--port", "36007"];
    assert.throws(() => renderAscendPreset(recipe), /decode HTTP.*prefill Mooncake\w+ worker ports 36000–36007.*overlap/);
    decode.args = ["--port", "36008"];
    assert.doesNotThrow(() => renderAscendPreset(recipe));
    decode.args = ["--port", "8100"];
    decode.json_args["--kv-transfer-config"] = { kv_connector: "NixlConnector" };
    decode.env.VLLM_NIXL_SIDE_CHANNEL_PORT = "36006";
    assert.throws(() => renderAscendPreset(recipe), /worker ports 36000–36007.*decode NIXL side-channel.*overlap/);
    delete decode.json_args["--kv-transfer-config"];
  }
});

test("shared Ascend layerwise push binds consumer workers and schedulers", () => {
  const recipe = sharedAscendPdRecipe();
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  for (const name of ["MooncakePushConnector", "MooncakeConnectorV2"]) {
    const transfer = { kv_connector: name, kv_port: 36000, kv_connector_extra_config: { use_layerwise: true } };
    for (const role of [prefill, decode]) role.json_args["--kv-transfer-config"] = transfer;
    // Decode's four TP2 replicas bind eight worker ports plus four schedulers.
    prefill.args = ["--port", "36007"];
    assert.throws(() => renderAscendPreset(recipe), /prefill HTTP.*decode Mooncake\w+ worker ports 36000–36007.*overlap/);
    prefill.args = ["--port", "36011"];
    assert.throws(() => renderAscendPreset(recipe), /prefill HTTP.*decode Mooncake\w+ scheduler ports 36008–36011.*overlap/);
    prefill.args = ["--port", "36012"];
    assert.doesNotThrow(() => renderAscendPreset(recipe));
  }
});

test("shared native Mooncake checks its local bootstrap and skips externally managed listeners", () => {
  const recipe = sharedAscendPdRecipe("h100");
  const preset = recipe.presets.ascend_pd;
  preset.select = { pd_router: "vllm", pd_connector: "mooncake" };
  const { prefill, decode } = preset.roles;
  decode.args = ["--port", "8998"];
  assert.throws(() => renderAscendPreset(recipe), /decode HTTP.*prefill Mooncake bootstrap ports 8998.*overlap/);
  prefill.env.VLLM_MOONCAKE_BOOTSTRAP_PORT = "8999";
  assert.doesNotThrow(() => renderAscendPreset(recipe));
  decode.args = ["--port", "8999"];
  assert.throws(() => renderAscendPreset(recipe), /prefill Mooncake bootstrap ports 8999.*overlap/);
  prefill.json_args["--kv-transfer-config"] = { kv_connector_extra_config: { bootstrap_server_address: "host:8999" } };
  assert.doesNotThrow(() => renderAscendPreset(recipe));
  prefill.json_args["--kv-transfer-config"] = { kv_connector_module_path: "site.connector" };
  assert.doesNotThrow(() => renderAscendPreset(recipe));
  prefill.json_args["--kv-transfer-config"] = { kv_role: "kv_both" };
  assert.throws(() => renderAscendPreset(recipe), /prefill Mooncake bootstrap ports 8999.*overlap/);
});

test("a point can switch back to the ordinary dedicated-node rendering", () => {
  const fixture = sharedAscendPdRecipe();
  const preset = fixture.presets.ascend_pd;
  preset.roles.prefill.nodes = 1;
  preset.roles.decode.nodes = 1;
  delete preset.shared_node;
  const ordinary = renderAscendPreset(fixture);
  assert.equal(Object.hasOwn(ordinary, "shared_node"), false);
  assert.equal(Object.hasOwn(ordinary.decode, "devices"), false);
  assert.equal(flag(ordinary.decode.argv, "--data-parallel-address"), "$DECODE_NODE_1");
  const savedHosts = { PREFILL_NODE_1: "192.0.2.10", DECODE_NODE_1: "192.0.2.11" };
  const dedicatedRouter = substitute(ordinary.router.command, savedHosts);
  assert.ok(dedicatedRouter.includes(savedHosts.PREFILL_NODE_1) && dedicatedRouter.includes(savedHosts.DECODE_NODE_1));
  preset.shared_node = true;
  preset.points = { dedicated: { label: "Dedicated nodes", shared_node: false } };
  assert.deepEqual(renderAscendPreset(fixture, "dedicated"), { ...ordinary, preset_point: "dedicated" });
});

test("a shared preset must satisfy both the physical host and per-pool device floors", () => {
  const recipe = sharedAscendPdRecipe();
  recipe.strategy_min_gpus = { pd_cluster: 32 };
  assert.throws(() => renderAscendPreset(recipe), /shared_node has 16 devices.*pd_cluster requires 32/);
  recipe.strategy_min_gpus = { dep: 16 };
  assert.throws(() => renderAscendPreset(recipe), /decode: shared_node assigns 8 devices/);
});

test("dedicated PD repeats each role's ordered device selection on its own hosts", () => {
  const fixture = ascendPdRecipe();
  const { prefill, decode } = fixture.presets.ascend_pd.roles;
  Object.assign(prefill, { nodes: 2, pp: 2, devices: [6, 2], args: ["--port", "8123"] });
  Object.assign(decode, { nodes: 2, tp: 2, devices: [6, 2, 5, 7], args: ["--port", "8123"] });
  const r = renderAscendPreset(fixture);
  assert.equal(r.shared_node, undefined);
  assert.equal(r.prefill.tp, 2);
  assert.equal(r.prefill.poolGpus, 4);
  assert.equal(r.decode.poolGpus, 8);
  assert.equal(r.decode.dpLocal, 2);
  assert.equal(r.decode.dpSize, 4);
  assert.equal(flag(r.decode.node_commands[1].argv, "--data-parallel-start-rank"), "2");
  assert.deepEqual(kvCfg(r, "decode").kv_connector_extra_config, {
    prefill: { dp_size: 1, tp_size: 2, pp_size: 2 }, decode: { dp_size: 4, tp_size: 2, pp_size: 1 },
  });
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$PREFILL_NODE_1", "--prefiller-ports", "8123",
    "--decoder-hosts", "$DECODE_NODE_1", "$DECODE_NODE_1", "$DECODE_NODE_2", "$DECODE_NODE_2",
    "--decoder-ports", "8123", "8124", "8123", "8124",
  ]);
  for (const name of ["prefill", "decode"]) {
    const ids = fixture.presets.ascend_pd.roles[name].devices;
    const role = r[name];
    assert.deepEqual(role.devices, ids);
    assert.equal(role.node_commands.length, 2);
    for (const node of [role, ...role.node_commands]) {
      assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, ids.join(","));
      assert.deepEqual(node.docker_argv.filter(arg => /^\/dev\/davinci\d+$/.test(arg)), ids.map(id => `/dev/davinci${id}`));
      assert.deepEqual([...node.docker_command.matchAll(/--device \/dev\/davinci(\d+)\b/g)].map(match => Number(match[1])), ids);
    }
  }
});

test("a device list can scope just one dedicated role and rejects contradictory masks or widths", () => {
  const fixture = ascendPdRecipe();
  const baseline = renderAscendPreset(fixture);
  const preset = fixture.presets.ascend_pd;
  preset.shared_node = false;
  preset.roles.decode.devices = [7, 5, 3, 1];
  const r = renderAscendPreset(fixture);
  assert.equal(r.prefill.devices, undefined);
  assert.equal(r.prefill.tp, baseline.prefill.tp);
  assert.deepEqual(r.prefill.env, baseline.prefill.env);
  assert.equal(r.prefill.docker_argv.filter(arg => /^\/dev\/davinci\d+$/.test(arg)).length, 8);
  assert.equal(r.decode.dpLocal, 1);
  preset.roles.decode.env.ASCEND_RT_VISIBLE_DEVICES = "0,1,2,3";
  assert.throws(() => renderAscendPreset(fixture), /ASCEND_RT_VISIBLE_DEVICES/);
  delete preset.roles.decode.env.ASCEND_RT_VISIBLE_DEVICES;
  preset.roles.decode.devices = [7, 5, 3];
  assert.throws(() => renderAscendPreset(fixture), /PD decode/i);
});

test("dedicated GPU pools preserve device order and reject competing ROCm masks", () => {
  for (const hw of ["h100", "mi300x"]) {
    const fixture = ascendPdRecipe();
    fixture.meta.hardware = { [hw]: "supported" };
    fixture.variants.default.supported_hardware = [hw];
    const preset = fixture.presets.ascend_pd;
    Object.assign(preset, { hardware: hw, select: { pd_router: "vllm", pd_connector: "nixl" } });
    Object.assign(preset.roles.prefill, { nodes: 1, pp: 1, devices: [5, 1] });
    const r = renderAscendPreset(fixture);
    assert.equal(r.prefill.tp, 2);
    assert.equal(r.prefill.env.CUDA_VISIBLE_DEVICES, "5,1");
    if (hw === "mi300x") {
      for (const key of ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]) {
        preset.roles.prefill.env[key] = "1,5";
        assert.throws(() => renderAscendPreset(fixture), new RegExp(key));
        delete preset.roles.prefill.env[key];
      }
    }
  }
});

test("Ascend internal DEP serves two local decode ranks at one endpoint", () => {
  const fixture = ascendPdRecipe();
  const preset = fixture.presets.ascend_pd;
  preset.roles.decode.nodes = 1;
  const external = renderAscendPreset(fixture);
  preset.roles.decode.data_parallel_lb = "external";
  assert.deepEqual(renderAscendPreset(fixture), external);

  preset.roles.decode.data_parallel_lb = "internal";
  const internal = renderAscendPreset(fixture);
  assert.doesNotMatch(internal.decode.command, /--data-parallel-(?:rank|start-rank|[\w-]+-lb)\b/);
  assert.equal(flag(internal.decode.argv, "--data-parallel-size"), "2");
  assert.equal(flag(internal.decode.argv, "--data-parallel-size-local"), "2");
  assert.equal(kvCfg(internal, "decode").kv_connector_extra_config.decode.dp_size, 2);
  assert.deepEqual(internal.router.argv.slice(internal.router.argv.indexOf("--decoder-hosts")),
    ["--decoder-hosts", "$DECODE_NODE_1", "--decoder-ports", "8002"]);

  preset.roles.prefill.data_parallel_lb = "internal"; // The prefill pool uses TP across four nodes.
  assert.deepEqual(renderAscendPreset(fixture), internal);
  preset.points = { external: { label: "External DP", roles: { decode: { data_parallel_lb: "external" } } } };
  assert.deepEqual(renderAscendPreset(fixture, "external"), { ...external, preset_point: "external" });
});

test("the vLLM router ignores a role's data_parallel_lb", () => {
  const fixture = ascendPdRecipe();
  const preset = fixture.presets.ascend_pd;
  Object.assign(preset.select, { pd_router: "vllm", pd_connector: "nixl" });
  const baseline = renderAscendPreset(fixture);
  assert.equal(baseline.pd_router, "vllm");
  preset.roles.decode.data_parallel_lb = "internal";
  assert.deepEqual(renderAscendPreset(fixture), baseline);
});

test("Ascend internal DEP rejects multiple nodes and conflicting final flags", () => {
  const fixture = ascendPdRecipe();
  const decode = fixture.presets.ascend_pd.roles.decode;
  decode.data_parallel_lb = "internal";
  assert.throws(() => renderAscendPreset(fixture), /Invalid preset ascend_pd .*PD decode: .*one dedicated node/);

  decode.nodes = 1;
  const pools = ascendPdPools();
  pools.decode.nodes = 2; // A reader raises the node count after choosing the preset.
  const run = () => ascend(fixture, 0, "mooncake_ascend", strategies, [], pools);
  assert.throws(run, { name: "RangeError", message: /^PD decode: .*one dedicated node/ });

  pools.decode.nodes = 1;
  for (const args of [
    ["--data-parallel-hybrid-lb"], ["-dph"], ["--data-parallel-multi-port-external-lb"], ["-dpm"],
    ["--data-parallel-external-lb"], ["-dpe"], ["--data-parallel-rank", "0"], ["-dpn", "0"],
    ["--data-parallel-start-rank", "0"], ["-dpr", "0"],
  ]) {
    decode.args = args;
    assert.throws(run, { name: "RangeError", message: /^PD decode: .*flags conflict/ }, args.join(" "));
  }

  decode.args = ["-dpl", "1"];
  assert.throws(run, { name: "RangeError", message: /^PD decode: --data-parallel-size-local conflicts with the role topology/ });
  decode.args = ["-dpl", "2"];
  assert.doesNotThrow(run);
});

test("PD topology placeholders, role edits and connector selection share the final pool layout", () => {
  const fixture = ascendPdRecipe();
  const r = ascend(fixture, 0, "mooncake_ascend", strategies, ["spec_decoding"]);
  for (const role of ["prefill", "decode"]) {
    assert.deepEqual(kvCfg(r, role).kv_connector_extra_config, {
      prefill: { dp_size: 1, tp_size: 8, pp_size: 4 },
      decode: { dp_size: 8, tp_size: 4, pp_size: 1 },
    });
    assert.equal(r[role].argv[2], "test/Ascend-PD-W8A8");
  }
  assert.ok(!r.prefill.argv.includes("--max-model-len"));
  assert.equal(flag(r.decode.argv, "--max-model-len"), "1024");
  assert.equal(JSON.parse(flag(r.decode.argv, "--speculative-config")).num_speculative_tokens, 3);
  for (const role of ["prefill", "decode"]) assert.ok(!ascend(fixture)[role].argv.includes("--speculative-config"));
  const stored = ascend(fixture, 0, "mooncake_ascend", strategies, [], ascendPdPools(), "simple");
  assert.deepEqual(kvCfg(stored, "prefill").kv_connector_extra_config.connectors.map((c) => c.kv_connector),
    ["MooncakeConnectorV2", "SimpleCPUOffloadConnector"]);
  assert.equal(kvCfg(stored, "decode").kv_connector, "MooncakeConnectorV2");

  const custom = structuredClone(strategies);
  custom.pd_cluster.connectors.other = {
    brands: ["Huawei"], routers: ["ascend"],
    prefill: { config: { kv_connector: "OtherConnector", kv_role: "kv_producer", kv_connector_extra_config: { tp: "{prefill_tp_size}" } } },
    decode: { config: { kv_connector: "OtherConnector", kv_role: "kv_consumer" } },
  };
  const catalogFixture = ascendPdRecipe();
  for (const role of ["prefill", "decode"]) delete catalogFixture.presets.ascend_pd.roles[role].json_args["--kv-transfer-config"];
  const other = ascend(catalogFixture, 0, "other", custom);
  assert.equal(other.kvConnector.selected, "other");
  assert.deepEqual(kvCfg(other, "prefill"), { kv_connector: "OtherConnector", kv_role: "kv_producer", kv_connector_extra_config: { tp: 8 } });
  assert.equal(kvCfg(other, "decode").kv_connector, "OtherConnector");

  for (const pp of [5, 3]) {
    fixture.presets.ascend_pd.roles.prefill.pp = pp;
    assert.throws(() => ascend(fixture), RangeError, "invalid TP/PP capacity must not produce commands");
  }
  const inconsistent = ascendPdRecipe();
  inconsistent.presets.ascend_pd.roles.decode.args = ["--tensor-parallel-size", "2"];
  assert.throws(() => ascend(inconsistent), RangeError, "late flags must not disagree with the router and connector topology");
});

// Two eight-device nodes per engine, matching the ordinary 950DT GLM topology:
// PP2/TP8 Prefill and external DP16/TP1 Decode. Instances own disjoint hosts.
function instanceRecipe(prefills, decodes) {
  const fixture = ascendPdRecipe();
  const { prefill, decode } = fixture.presets.ascend_pd.roles;
  Object.assign(prefill, { nodes: 2, pp: 2, args: ["--seed", "7"] });
  Object.assign(decode, { nodes: 2, tp: 1 });
  if (prefills > 1) prefill.instances = [
    { engine_id: "0" },
    { engine_id: "P-west", args: ["--port", "8100", "--max-num-seqs", "32"],
      env: { HCCL_BUFFSIZE: "256" }, remove_args: ["--seed"] },
  ];
  if (decodes > 1) decode.instances = [{}, { args: ["--port", "8200"] }];
  return fixture;
}

function instanceNodes(role, count) {
  if (count === 1 && !role.instances) return [role.node_commands];
  assert.ok(Array.isArray(role.instances), "publish the nodes of every declared instance");
  assert.deepEqual(role.instances.map((instance) => instance.instance_index), Array.from({ length: count }, (_, i) => i));
  return role.instances.map((instance) => instance.node_commands);
}

test("dedicated roles keep literal HOST_* strings and the authored supervisor flag spelling", () => {
  const fixture = instanceRecipe(2, 2);
  const { decode } = fixture.presets.ascend_pd.roles;
  decode.args = ["--data-parallel-supervisor-port=9257"];
  decode.json_args["--kv-transfer-config"] = { kv_connector_extra_config: { tag: "$HOST_A3" } };
  const { instances } = renderAscendPreset(fixture).decode;
  for (const { node_commands } of instances) {
    for (const node of node_commands) {
      assert.ok(node.argv.includes("--data-parallel-supervisor-port=9257"));
      for (const command of [node.command, node.docker_command]) assert.ok(command.includes('"tag":"$HOST_A3"'));
    }
  }
});

test("instance workers bind locally and resolve role address templates against their own hosts", () => {
  for (const nodes of [1, 2]) {
    const recipe = instanceRecipe(2, 2);
    const { prefill, decode } = recipe.presets.ascend_pd.roles;
    prefill.env.CONTROL = "tcp://$PREFILL_NODE_1:9000";
    prefill.env.VLLM_HOST_IP = "${PREFILL_NODE_1}";
    decode.nodes = nodes;
    decode.args = nodes === 1 ? ["--host=$DECODE_NODE_1"] : ["--host", "$DECODE_NODE_1"];
    decode.args.push("--data-parallel-address", "${DECODE_NODE_1}");
    Object.assign(decode.env, {
      MASTER_ADDR: "$DECODE_NODE_1",
      SIDE_CHANNEL: "tcp://${DECODE_NODE_1}:9100",
    });
    decode.json_args["--kv-transfer-config"] = {
      kv_ip: "$DECODE_NODE_1",
      kv_connector_extra_config: {
        addresses: ["${DECODE_NODE_1}suffix", "$PREFILL_NODE_1", "$DECODE_NODE_10", "$DECODE_NODE_1suffix"],
      },
    };
    const r = renderAscendPreset(recipe);
    const tpFollower = r.prefill.instances[1].node_commands[1];
    assert.equal(tpFollower.env.CONTROL, "tcp://$PREFILL_NODE_3:9000");
    assert.equal(tpFollower.env.VLLM_HOST_IP, "${PREFILL_NODE_4}");
    for (const [i, group] of r.decode.instances.entries()) {
      const head = `DECODE_NODE_${i * nodes + 1}`;
      for (const [rank, node] of group.node_commands.entries()) {
        const local = `DECODE_NODE_${i * nodes + rank + 1}`;
        assert.equal(node.env.MASTER_ADDR, "$" + head);
        assert.equal(node.env.HCCL_IF_IP, "$" + local);
        assert.equal(node.env.SIDE_CHANNEL, "tcp://${" + local + "}:9100");
        for (const argv of [node.argv, node.docker_argv]) {
          if (nodes === 1) assert.ok(argv.includes("--host=$" + local));
          else assert.equal(flag(argv, "--host"), "$" + local);
          assert.equal(flag(argv, "--data-parallel-address"), "${" + head + "}");
          const config = JSON.parse(flag(argv, "--kv-transfer-config"));
          assert.equal(config.engine_id, `decode-${i}`);
          assert.equal(config.kv_ip, "$" + head);
          assert.deepEqual(config.kv_connector_extra_config.addresses,
            ["${" + head + "}suffix", "$PREFILL_NODE_1", "$DECODE_NODE_10", "$DECODE_NODE_1suffix"]);
        }
      }
    }
    delete decode.instances;
    delete prefill.instances;
    const plain = renderAscendPreset(recipe);
    assert.equal(plain.decode.env.SIDE_CHANNEL, "tcp://${DECODE_NODE_1}:9100");
    assert.equal(kvCfg(plain, "decode").kv_ip, "$DECODE_NODE_1");
  }
});

test("dedicated instances repeat the role's ordered devices and UB mounts on each host", () => {
  const recipe = instanceRecipe(2, 2);
  recipe.variants.default.hardware_overrides = { ascend_950dt: { docker_ub: true } };
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  prefill.devices = [6, 2];
  decode.devices = [7, 5, 3];
  const r = renderAscendPreset(recipe);
  assert.equal(r.node_count, 8);
  assert.equal(r.prefill.tp, 2);
  assert.equal(r.decode.dpLocal, 3);
  assert.equal(r.decode.dpSize, 6);
  for (const role of ["prefill", "decode"]) {
    const ids = recipe.presets.ascend_pd.roles[role].devices;
    for (const [i, nodes] of instanceNodes(r[role], 2).entries()) {
      const head = `$${role.toUpperCase()}_NODE_${2 * i + 1}`;
      for (const [rank, node] of nodes.entries()) {
        const cfg = JSON.parse(flag(node.argv, "--kv-transfer-config"));
        assert.equal(cfg.engine_id, role === "prefill" ? prefill.instances[i].engine_id : `decode-${i}`);
        assert.equal(flag(node.argv, role === "prefill" ? "--master-addr" : "--data-parallel-address"), head);
        if (role === "decode") assert.equal(flag(node.argv, "--data-parallel-start-rank"), String(3 * rank));
        assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, ids.join(","));
        assert.deepEqual(node.docker_argv.filter(arg => /^\/dev\/davinci\d+$/.test(arg)), ids.map(id => `/dev/davinci${id}`));
        assert.deepEqual([...node.docker_command.matchAll(/--device \/dev\/davinci(\d+)\b/g)].map(match => Number(match[1])), ids);
        for (const resource of ["/dev/uburma", "/etc/hixlep:/etc/hixlep:ro", "memlock=-1:-1"]) {
          assert.ok(node.docker_argv.includes(resource));
          assert.ok(node.docker_command.includes(resource));
        }
      }
    }
  }
  const decoderHosts = r.router.argv.slice(r.router.argv.indexOf("--decoder-hosts") + 1, r.router.argv.indexOf("--decoder-ports"));
  assert.deepEqual(decoderHosts, [1, 2, 3, 4].flatMap(n => Array(3).fill(`$DECODE_NODE_${n}`)));
});

test("a shared-node pool rejects even one explicitly declared instance", () => {
  for (const role of ["prefill", "decode"]) {
    const fixture = sharedAscendPdRecipe("ascend_950dt");
    fixture.presets.ascend_pd.roles[role].instances = [{}];
    assert.throws(() => renderAscendPreset(fixture), /shared_node.*instances/);
  }
});

for (const [prefills, decodes] of [[2, 1], [1, 2], [2, 2]]) {
  test(`Ascend ${prefills}P${decodes}D routes every endpoint and restarts ranks within each instance`, () => {
    const fixture = instanceRecipe(prefills, decodes);
    for (const [role, config] of Object.entries(fixture.presets.ascend_pd.roles)) {
      config.json_args["--kv-transfer-config"] = { MooncakeConnectorV2: {
        kv_connector: "MooncakeConnectorV1", kv_port: role === "prefill" ? "30000" : "30300",
        kv_connector_extra_config: { use_ascend_direct: true, prefill: { pp_layer_partition: "42,36" } },
      } };
    }
    const r = renderAscendPreset(fixture);
    assert.equal(r.node_count, (prefills + decodes) * 2);
    const implicit = ascend(fixture, 0, "mooncake_ascend", strategies, [], null);
    assert.equal(implicit.prefill.nodes, 2);
    assert.equal(implicit.decode.nodes, 2);
    assert.deepEqual(implicit.router.argv, r.router.argv);
    const pHosts = [], pPorts = [], dHosts = [], dPorts = [];
    for (const [index, nodes] of instanceNodes(r.prefill, prefills).entries()) {
      const head = `$PREFILL_NODE_${index * 2 + 1}`;
      pHosts.push(head);
      pPorts.push(index === 0 ? "8001" : "8100");
      assert.deepEqual(nodes.map((node) => node.node_rank), [0, 1]);
      for (const node of nodes) {
        assert.equal(flag(node.argv, "--tensor-parallel-size"), "8");
        assert.equal(flag(node.argv, "--pipeline-parallel-size"), "2");
        assert.equal(flag(node.argv, "--nnodes"), "2");
        assert.equal(flag(node.argv, "--node-rank"), String(node.node_rank));
        assert.equal(flag(node.argv, "--master-addr"), head);
        assert.equal(node.env.HCCL_IF_IP, `$PREFILL_NODE_${index * 2 + node.node_rank + 1}`);
        assert.equal(node.argv.includes("--headless"), node.node_rank === 1);
        assert.equal(flag(node.argv, "--port"), pPorts.at(-1));
        assert.equal(node.argv.includes("--seed"), index === 0);
        assert.equal(node.env.HCCL_BUFFSIZE, index === 1 ? "256" : undefined);
        if (index === 1) assert.equal(flag(node.argv, "--max-num-seqs"), "32");
        const cfg = JSON.parse(flag(node.argv, "--kv-transfer-config"));
        if (prefills > 1) assert.equal(cfg.engine_id, index === 0 ? "0" : "P-west");
        assert.equal(cfg.kv_connector, "MooncakeConnectorV1");
        assert.equal(cfg.kv_port, "30000");
        assert.deepEqual(cfg.kv_connector_extra_config.prefill, { dp_size: 1, tp_size: 8, pp_size: 2, pp_layer_partition: "42,36" });
        assert.equal(cfg.kv_connector_extra_config.decode.dp_size, 16);
      }
    }
    for (const [index, nodes] of instanceNodes(r.decode, decodes).entries()) {
      const port = index === 0 ? 8002 : 8200;
      assert.deepEqual(nodes.map((node) => node.node_rank), [0, 1]);
      for (const node of nodes) {
        const host = `$DECODE_NODE_${index * 2 + node.node_rank + 1}`;
        assert.equal(node.env.HCCL_IF_IP, host);
        assert.equal(flag(node.argv, "--data-parallel-address"), `$DECODE_NODE_${index * 2 + 1}`);
        assert.equal(flag(node.argv, "--data-parallel-start-rank"), String(node.node_rank * 8));
        assert.equal(flag(node.argv, "--data-parallel-size"), "16");
        assert.equal(flag(node.argv, "--data-parallel-size-local"), "8");
        assert.ok(node.argv.includes("--data-parallel-multi-port-external-lb"));
        const cfg = JSON.parse(flag(node.argv, "--kv-transfer-config"));
        assert.equal(cfg.kv_connector, "MooncakeConnectorV1");
        assert.equal(cfg.kv_port, "30300");
        if (decodes > 1) assert.equal(cfg.engine_id, `decode-${index}`);
        dHosts.push(...Array(8).fill(host));
        dPorts.push(...Array.from({ length: 8 }, (_, rank) => String(port + rank)));
      }
    }
    const argv = r.router.argv;
    assert.deepEqual(argv.slice(argv.indexOf("--prefiller-hosts")),
      ["--prefiller-hosts", ...pHosts, "--prefiller-ports", ...pPorts, "--decoder-hosts", ...dHosts, "--decoder-ports", ...dPorts]);
  });
}

test("each instance applies root and child KV edits after connector composition", () => {
  const fixture = instanceRecipe(2, 1);
  const preset = fixture.presets.ascend_pd;
  preset.select.kv_offload = "simple";
  for (const [i, instance] of preset.roles.prefill.instances.entries()) {
    const port = i === 0 ? 30000 : 30200;
    instance.json_args = { "--kv-transfer-config": { kv_port: port, MooncakeConnectorV2: { kv_port: port } } };
  }
  const r = renderAscendPreset(fixture);
  for (const [index, nodes] of instanceNodes(r.prefill, 2).entries()) {
    for (const node of nodes) {
      const config = JSON.parse(flag(node.argv, "--kv-transfer-config"));
      const [transfer, offload] = config.kv_connector_extra_config.connectors;
      assert.equal(config.kv_connector, "MultiConnector");
      assert.equal(config.engine_id, index === 0 ? "0" : "P-west");
      assert.equal(config.kv_port, index === 0 ? 30000 : 30200);
      assert.equal(transfer.kv_port, config.kv_port);
      assert.equal(transfer.kv_connector, "MooncakeConnectorV2");
      assert.ok(!Object.hasOwn(transfer, "engine_id"));
      assert.equal(offload.kv_connector, "SimpleCPUOffloadConnector");
      assert.equal(offload.kv_port, undefined);
    }
  }
});

test("MultiConnector sets the instance ID once and rejects conflicting child IDs", () => {
  const fixture = instanceRecipe(1, 1);
  const preset = fixture.presets.ascend_pd;
  preset.select.kv_offload = "simple";
  const role = preset.roles.prefill;
  role.instances = [{ engine_id: "P" }];
  const transfer = { engine_id: "P" };
  role.json_args["--kv-transfer-config"] = { MooncakeConnectorV2: transfer };
  const cfg = kvCfg(renderAscendPreset(fixture), "prefill");
  assert.equal(cfg.engine_id, "P");
  assert.ok(cfg.kv_connector_extra_config.connectors.every((c) => !Object.hasOwn(c, "engine_id")));
  transfer.engine_id = "other-P";
  assert.throws(() => renderAscendPreset(fixture), /child engine_id conflicts/);
});

test("PD query selection selects one launch and publishes all instance launches in JSON, Docker and Markdown", () => {
  const fixture = instanceRecipe(2, 2);
  const first = renderAscendPreset(fixture);
  const query = new URLSearchParams({
    hardware: "ascend_950dt", strategy: "pd_cluster", preset: "ascend_pd", features: "none",
    prefill_instance: "1", prefill_rank: "1", decode_instance: "1", decode_rank: "0",
  });
  const resolved = resolveSelection(fixture, query, strategies, taxonomy);
  const urls = selectionUrls("https://recipes.example", fixture.hf_id, query, "ascend_950dt");
  const markdown = selectionMarkdown(fixture, resolved, { taxonomy, strategies, urls });
  for (const [role, rank] of [["prefill", 1], ["decode", 0]]) {
    const selected = resolved.rendering[role];
    assert.equal(new URL(urls.json).searchParams.get(`${role}_instance`), "1");
    assert.equal(resolved.selection.pd[role].instance, 1);
    assert.equal(selected.current_instance, 1);
    assert.deepEqual(selected.instances, first[role].instances);
    assert.deepEqual(selected.node_commands, selected.instances[1].node_commands);
    assert.deepEqual(selected.argv, selected.node_commands[rank].argv);
    for (const { node_commands } of selected.instances) {
      for (const node of node_commands) {
        assert.equal(flag(node.docker_argv, "--kv-transfer-config"), flag(node.argv, "--kv-transfer-config"));
        assert.equal(flag(node.docker_argv, "--port"), flag(node.argv, "--port"));
        assert.ok(node.docker_argv.includes(`HCCL_IF_IP=${node.env.HCCL_IF_IP}`));
        assert.ok(markdown.includes(node.command) && markdown.includes(node.docker_command));
      }
    }
  }
  assert.deepEqual(first.router.argv, resolved.rendering.router.argv);
});

test("remove_env affects every node of just the selected PD instance and respects role topology", () => {
  const fixture = instanceRecipe(2, 2);
  const preset = fixture.presets.ascend_pd;
  preset.env = { ...preset.env, HCCL_CONNECT_TIMEOUT: "600" };
  const instance = preset.roles.prefill.instances[1];
  instance.remove_env = ["HCCL_CONNECT_TIMEOUT"];
  const result = renderAscendPreset(fixture);
  for (const node of result.prefill.instances[1].node_commands) {
    assert.ok(!Object.hasOwn(node.env, "HCCL_CONNECT_TIMEOUT"));
    assert.ok(!node.docker_argv.includes("HCCL_CONNECT_TIMEOUT=600"));
    assert.equal(node.env.HCCL_BUFFSIZE, "256");
  }
  for (const sibling of [result.prefill.instances[0], ...result.decode.instances]) {
    for (const node of sibling.node_commands) assert.equal(node.env.HCCL_CONNECT_TIMEOUT, "600");
  }
  for (const key of ["HCCL_IF_IP", "ASCEND_RT_VISIBLE_DEVICES", "VLLM_DP_RANK"]) {
    instance.remove_env = [key];
    assert.throws(() => renderAscendPreset(fixture), /prefill\.instances\[1\].*remove_env.*role topology/);
  }
});

test("strict rendering validates an unselected instance against its role topology", () => {
  const fixture = instanceRecipe(2, 2);
  fixture.presets.ascend_pd.roles.decode.instances[1].args.push("--tensor-parallel-size", "2");
  assert.throws(() => renderAscendPreset(fixture), /decode.*tensor-parallel-size/i);
});

test("a point can replace one role's instance list while inheriting the other role", () => {
  const fixture = instanceRecipe(2, 2);
  const preset = fixture.presets.ascend_pd;
  preset.points = { small: { label: "One prefill", roles: { prefill: { instances: [{ engine_id: "small-P" }] } } } };
  const small = renderAscendPreset(fixture, "small");
  assert.equal(small.prefill.nodes, 2);
  assert.deepEqual(small.prefill.instances.map((instance) => instance.engine_id), ["small-P"]);
  assert.deepEqual(small.decode.instances.map((instance) => instance.engine_id), ["decode-0", "decode-1"]);
  assert.equal(small.node_count, 6);
  assert.doesNotMatch(small.router.command, /PREFILL_NODE_[34]/);
});

test("the native and Docker worker shells preserve instance environment values", () => {
  const fixture = instanceRecipe(2, 1);
  const values = {
    ASCEND_LOCAL_COMM_RES: '{"version":"1.3"}',
    TUNING_TEXT: "cost $5 and $TUNING_LABEL, 'quoted', `printf wrong` and $(printf wrong)",
    TUNING_CACHE: "${recipe_cache}/models",
    TUNING_CONFIG_PATH: "/tmp/worker's config.json",
    HCCL_SOCKET_IFNAME: "$NIC_NAME",
  };
  Object.assign(fixture.presets.ascend_pd.roles.prefill.instances[1].env, values, {
    OPTIONAL_NIC: "${OPTIONAL_NIC}",
  });
  fixture.presets.ascend_pd.roles.prefill.env.LD_LIBRARY_PATH = "/opt/mooncake:$LD_LIBRARY_PATH";
  const query = new URLSearchParams({ hardware: "ascend_950dt", strategy: "pd_cluster",
    preset: "ascend_pd", prefill_instance: "1", features: "none" });
  const resolved = resolveSelection(fixture, query, strategies, taxonomy);
  const node = resolved.rendering.prefill.node_commands[0];
  const urls = selectionUrls("https://recipes.example", fixture.hf_id, query, "ascend_950dt");
  const markdown = selectionMarkdown(fixture, resolved, { taxonomy, strategies, urls });
  const native = markdown.split("```bash\n").map((s) => s.split("\n```")[0]).find((s) => s.endsWith(node.command));
  assert.ok(native);
  assert.match(native, /^export OPTIONAL_NIC$/m);

  const shell = process.env.RECIPES_TEST_SHELL || (process.platform === "win32"
    ? path.join(process.env.ProgramFiles || "C:/Program Files", "Git/bin/bash.exe") : "/bin/sh");
  const env = { ...process.env, NIC_NAME: "test NIC", PREFILL_NODE_3: "10.0.0.3",
    TUNING_LABEL: "two words", recipe_cache: "/tmp/cache with spaces", LD_LIBRARY_PATH: "/opt/host/lib" };
  const run = (script) => execFileSync(shell, ["-c", script], { env, encoding: "utf8" }).split("\0").slice(0, -1);
  const expected = { ...values, HCCL_SOCKET_IFNAME: env.NIC_NAME, HCCL_IF_IP: env.PREFILL_NODE_3,
    TUNING_TEXT: values.TUNING_TEXT.replace("$TUNING_LABEL", env.TUNING_LABEL),
    TUNING_CACHE: `${env.recipe_cache}/models`, LD_LIBRARY_PATH: "/opt/mooncake:/opt/host/lib" };
  const nativeEnv = Object.keys(expected).map((key) => `"$${key}"`).join(" ");
  assert.deepEqual(run(`vllm() { printf '%s\\0' ${nativeEnv}; }\n${native}`), Object.values(expected));
  const docker = run(`docker() { printf '%s\\0' "$@"; }\n${node.docker_command}`);
  for (const argv of [docker, node.docker_argv]) {
    assert.ok(argv.some((value, index) => value === "OPTIONAL_NIC" && argv[index - 1] === "-e"));
  }
  for (const [key, value] of Object.entries(expected)) {
    assert.ok(docker.includes(`${key}=${value}`), key);
    assert.ok(node.docker_argv.includes(`${key}=${node.env[key]}`), key);
  }
  assert.ok(docker.includes(`${values.TUNING_CONFIG_PATH}:${values.TUNING_CONFIG_PATH}:ro`));
});
