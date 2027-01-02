import assert from "node:assert/strict";
import { test } from "node:test";
import { validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

const hardware = { brand: "Huawei", gpu_count: 8 };
const cli = (config) => ["--kv-transfer-config", JSON.stringify(config)];
function multi(role, live = "MooncakeConnectorV2", layerwise = false) {
  return {
    kv_connector: "MultiConnector", kv_role: role, kv_port: "30000", engine_id: "0",
    kv_load_failure_policy: "fail", kv_connector_extra_config: { connectors: [
      { kv_connector: "AscendStoreConnector", kv_role: role,
        kv_connector_extra_config: { backend: "memcache", use_layerwise: layerwise, load_async: false } },
      { kv_connector: live, kv_role: role, kv_port: "30000", ...(live !== "MooncakeConnectorV2" && {
        kv_connector_extra_config: { prefill: { dp_size: 2, tp_size: 2 }, decode: { dp_size: 1, tp_size: 1 } },
      }) },
      { kv_connector: "PreemptOffloadConnector", kv_role: role,
        kv_connector_extra_config: { cpu_bytes_to_use_per_rank: 4294967296 } },
    ] },
  };
}

function preset() {
  return {
    strategy: "pd_cluster", hardware: "ascend_950dt", variants: ["default"], router_port: 9000,
    select: { pd_router: "ascend", pd_connector: "mooncake_ascend", kv_offload: "ascend_store_memcache" },
    pd_launch: { hosts: ["p", "d"], proxy: { host: "p" }, stages: [
      { start: ["p0", "p1", "d0"] }, { wait: { http_ready: ["p0", "p1", "d0"] } }, { start: ["proxy"] },
    ] },
    env: { MMC_LOCAL_CONFIG_PATH: "/conf/local.ini" },
    roles: {
      prefill: { parallelism: "dep", tp: 2, rank_arg: "rank", args: cli(multi("kv_producer", "MooncakeConnectorV1")), processes: [
        { id: "p0", host: "p", dp_start: 0, local_dp: 1, devices: [0,1], http_port: 8000 },
        { id: "p1", host: "p", dp_start: 1, local_dp: 1, devices: [2,3], http_port: 8001 },
      ] },
      decode: { parallelism: "tp", tp: 1, args: cli(multi("kv_consumer", "MooncakeConnectorV1")), processes: [
        { id: "d0", host: "d", dp_start: 0, local_dp: 1, devices: [0], http_port: 8000 },
      ] },
    },
  };
}

function render(p, strategies = loadStrategies()) {
  const recipe = ascendPdRecipe();
  recipe.presets = { example: p };
  return resolveCommand(recipe, "default", "pd_cluster", p.hardware, [], strategies, loadTaxonomy(),
    [], 1, null, {}, p.select.kv_offload, null, "python", "ascend", "http", null, "example", null, p.select.pd_connector);
}
function connector(worker) {
  return JSON.parse(worker.serve_argv[worker.serve_argv.indexOf("--kv-transfer-config") + 1]);
}

test("normal synthesis preserves full ordered connector trees, outer fields, and process overrides", () => {
  const p = preset();
  const different = multi("kv_producer", "MooncakeConnectorV1", true);
  different.engine_id = "1";
  const second = p.roles.prefill.processes[1];
  second.args = cli(different);
  second.kv_port = "33000";
  second.lookup_id = "7";
  const output = render(p);
  const [p0, p1] = output.prefill.processes;
  assert.deepEqual(connector(p0), multi("kv_producer", "MooncakeConnectorV1"));
  different.kv_port = "33000";
  different.kv_connector_extra_config.connectors[0].kv_connector_extra_config.lookup_rpc_port = "7";
  different.kv_connector_extra_config.connectors[1].kv_port = "33000";
  assert.deepEqual(connector(p1), different);
  assert.deepEqual(connector(output.decode.processes[0]), multi("kv_consumer", "MooncakeConnectorV1"));
  different.kv_port = "42000"; // independent outer port, not the child's base
  second.args = cli(different);
  second.kv_port = "33500";
  assert.equal(connector(render(p).prefill.processes[1]).kv_port, "42000");
});

// Kimi-K3.1-Pro §5.3.5 on 950DT: Prefill accesses the pool, Decode only
// receives the live KV transfer. The authored single-child tree is intentional.
// https://github.com/vllm-project/vllm-ascend/blob/5da459848f8859c3bcd707c4e6d464ddc20ef1db/docs/source/tutorials/models/Kimi-K3.1-Pro.md#L2036-L2066
function liveOnly(role) {
  return { kv_connector: "MultiConnector", kv_role: role, kv_connector_extra_config: {
    connectors: [{ kv_connector: "MooncakeConnectorV2", kv_role: role, kv_port: "30000" }],
  } };
}

for (const backend of ["memcache", "mooncake"]) test(backend + " pool access and config inputs follow each worker's connector tree", () => {
  const p = preset(), prefill = multi("kv_producer"), decode = liveOnly("kv_consumer");
  const configPath = backend === "memcache" ? "MMC_LOCAL_CONFIG_PATH" : "MOONCAKE_CONFIG_PATH";
  prefill.kv_connector_extra_config.connectors[0].kv_connector_extra_config.backend = backend;
  p.select.kv_offload = "ascend_store_" + backend;
  p.roles.prefill.args = cli(prefill);
  p.roles.decode.args = cli(decode);
  p.env = { [configPath]: "$POOL_CONFIG" };
  const output = render(p);
  assert.deepEqual(connector(output.decode.processes[0]), decode);
  assert.deepEqual(connector(output.prefill.processes[0]), prefill);
  assert.equal(output.prefill.processes[0].env[configPath], "$POOL_CONFIG");
  assert.equal(output.decode.processes[0].env[configPath], undefined);
  assert.deepEqual(output.pdLaunch.inputs.filter((field) => field.variable === "POOL_CONFIG").map((field) => field.host), ["p"]);
  assert.doesNotMatch(output.decode.command, /POOL_CONFIG|MOONCAKE_CONFIG_PATH|MMC_LOCAL_CONFIG_PATH|force_new_disk/);
  assert.deepEqual(output.pdLaunch.preflight.map((check) => check.host), backend === "memcache" ? ["p"] : []);
  if (backend === "mooncake") {
    assert.match(output.prefill.processes[0].preflight_command, /test -r "\$MOONCAKE_CONFIG_PATH"/);
    assert.doesNotMatch(output.decode.command, /unset MOONCAKE_MASTER/);
  }
  // Only Prefill needs a config; it may be supplied directly on that role.
  delete p.env[configPath];
  assert.throws(() => render(p), new RegExp("missing " + configPath));
  p.roles.prefill.env = { [configPath]: "/srv/pool/config" };
  assert.doesNotThrow(() => render(p));
});

test("an explicitly unpooled worker has no Store lookup override; a pooled preset requires a Store participant", () => {
  const p = preset();
  p.roles.prefill.args = cli(multi("kv_producer"));
  p.roles.decode.args = cli(liveOnly("kv_consumer"));
  const worker = p.roles.decode.processes[0];
  worker.lookup_id = "1";
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /lookup_id requires an AscendStoreConnector/);
  delete worker.lookup_id;
  p.roles.prefill.args = cli(liveOnly("kv_producer"));
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /at least one process with AscendStoreConnector/);

  // Preset JSON edits run after the raw flags. Check the actual worker's
  // resulting tree before emitting commands or requiring a pool file.
  const first = p.roles.prefill.processes[0];
  first.args = cli(multi("kv_producer"));
  const output = render(p);
  assert.match(output.prefill.processes[0].command, /force_new_disk/);
  assert.doesNotMatch(output.prefill.processes[1].command, /force_new_disk|MMC_LOCAL_CONFIG_PATH/);
  p.roles.prefill.json_args = { "--kv-transfer-config": { kv_connector_extra_config: liveOnly("kv_producer").kv_connector_extra_config } };
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  assert.throws(() => render(p), /at least one process with AscendStoreConnector/);
});

test("validate the role, topology and selected backend of the actual children", () => {
  for (const change of [
    (tree) => { tree.kv_role = "kv_consumer"; },
    (tree) => { tree.kv_connector_extra_config.connectors[0].kv_connector_extra_config.backend = "mooncake"; },
    (tree) => { tree.kv_connector_extra_config.connectors[1].kv_role = "kv_consumer"; },
    (tree) => { tree.kv_connector_extra_config.connectors[1].kv_connector_extra_config = { prefill: { tp_size: 42 } }; },
    (tree) => { tree.kv_connector_extra_config.connectors.splice(1, 1); },
    (tree) => { tree.kv_connector_extra_config.connectors.push(tree.kv_connector_extra_config.connectors[0]); },
  ]) {
    const p = preset(), tree = multi("kv_producer");
    change(tree);
    p.roles.prefill.args = cli(tree);
    assert.throws(() => validateAscendPoolLaunch(p, hardware), /kv-transfer-config/);
  }
  const p = preset();
  p.roles.decode.args = cli(multi("kv_consumer", "MooncakeHybridConnector"));
  assert.throws(() => render(p), /live transfer protocol differs/);
  const incomplete = multi("kv_producer", "MooncakeConnectorV1");
  delete incomplete.kv_connector_extra_config.connectors[1].kv_connector_extra_config.decode;
  p.roles.prefill.args = cli(incomplete);
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /requires the declared decode\.dp_size/);
});

test("the layerwise proxy uses the final live protocol from JSON edits or catalog defaults", () => {
  const p = preset();
  const proxy = p.pd_launch.proxy;
  Object.assign(proxy, { mode: "layerwise", bind: "$HOST_P" });
  const strategies = structuredClone(loadStrategies());
  const catalog = strategies.pd_cluster.connectors.mooncake_ascend;
  const push = { kv_connector_extra_config: { use_layerwise: true } };
  for (const cfg of Object.values(p.roles)) {
    delete cfg.args; // Both roles inherit the catalog's Mooncake V2 config.
    cfg.json_args = { "--kv-transfer-config": push };
  }
  const assertPush = () => {
    validateAscendPoolLaunch(p, hardware);
    const output = render(p, strategies);
    assert.match(output.router.argv[1], /load_balance_proxy_layerwise_server_example\.py$/);
    for (const worker of [...output.prefill.processes, ...output.decode.processes]) {
      const live = connector(worker).kv_connector_extra_config.connectors[0];
      assert.equal(live.kv_connector, "MooncakeConnectorV2");
      assert.equal(live.kv_connector_extra_config.use_layerwise, true);
    }
  };
  assertPush();
  for (const role of ["prefill", "decode"]) {
    delete p.roles[role].json_args;
    catalog[role].config.kv_connector_extra_config.use_layerwise = true;
  }
  assertPush();

  catalog.decode.config.kv_connector_extra_config.use_layerwise = false;
  assert.throws(() => render(p, strategies), /live transfer protocol differs/);
  catalog.prefill.config.kv_connector_extra_config.use_layerwise = false;
  assert.throws(() => render(p, strategies), /requires MooncakeConnectorV2 live layerwise push/);
  proxy.mode = "invalid";
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /proxy.mode/);
  proxy.mode = "layerwise";
  proxy.bind = "0.0.0.0";
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /reachable/);
  proxy.bind = "$HOST_P";
  proxy.args = ["--workers", "2"];
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /--workers/);
  delete proxy.args;
  p.roles.prefill.args = cli(multi("kv_producer"));
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /requires MooncakeConnectorV2 live layerwise push/);
});

test("shared Mooncake base reserves actual worker and scheduler listeners by rank", () => {
  const p = preset();
  // A V1 producer binds two workers per rank: 30000,30001 on rank 0;
  // 30002,30003 on rank 1. Both ranks have the same connector base.
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  p.roles.prefill.processes[0].http_port = 30003;
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /worker.*http_port|http_port.*worker/);
  // A V2 pull producer only binds the scheduler, one port per DP rank after
  // the complete world. The worker handshake ports are not local listeners.
  p.roles.prefill.args = cli(multi("kv_producer"));
  p.roles.decode.args = cli(multi("kv_consumer"));
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  p.roles.prefill.processes[0].http_port = 30005;
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /scheduler.*http_port|http_port.*scheduler/);
  p.roles.prefill.processes[0].http_port = 30003;
  assert.throws(() => validateAscendPoolLaunch(p, hardware, "dense"), /scheduler.*http_port|http_port.*scheduler/);
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware, "moe"));
  p.roles.prefill.processes[0].http_port = 8000;
  p.roles.prefill.processes[1].kv_port = 65535;
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /outside 1\.\.65535/);
});

test("non-layerwise Store reserves its default lookup IPC only within a DP index and runtime directory", () => {
  const p = preset();
  const d = p.roles.decode.processes[0];
  p.pd_launch.hosts = ["p"];
  Object.assign(d, { host: "p", devices: [4], http_port: 8200 });
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /lookup_id/);
  d.env = { VLLM_RPC_BASE_PATH: "/tmp//./" };
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /lookup_id/);
  d.env = { VLLM_RPC_BASE_PATH: "/decode" };
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  delete d.env;
  p.roles.decode.args = cli(multi("kv_consumer", "MooncakeConnectorV1", true));
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  const tree = multi("kv_consumer", "MooncakeConnectorV1");
  tree.kv_connector_extra_config.connectors[0].kv_connector_extra_config.mooncake_rpc_port = 7;
  p.roles.decode.args = cli(tree);
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
});

test("a multi-port supervisor cannot bind an API or transfer listener on its host", () => {
  const p = preset(), cfg = p.roles.decode, d = cfg.processes[0];
  p.roles.prefill.args = cli(multi("kv_producer"));
  cfg.args = cli(multi("kv_consumer"));
  Object.assign(d, { devices: [0, 1], local_dp: 2, http_port: 9255, http_ports: [9255, 9256] });
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /DP supervisor.*http_port/);
  cfg.args.push("--data-parallel-supervisor-port", "9330");
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
});

test("implicit DP and MP rendezvous ports are checked on the listening leader", () => {
  const p = preset();
  p.roles.prefill.processes[0].http_port = 29550;
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /rpc-port.*http_port|http_port.*rpc-port/);
  p.roles.prefill.args.push("--data-parallel-rpc-port", "29300");
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
  const cfg = p.roles.decode;
  cfg.args = cli(multi("kv_consumer"));
  p.roles.prefill.args = cli(multi("kv_producer"));
  p.roles.prefill.processes[0].http_port = 8000;
  cfg.tp = 2;
  const leader = cfg.processes[0];
  Object.assign(leader, { group: "mp", node_rank: 0, devices: [0], http_port: 29501 });
  cfg.processes.unshift({ id: "dworker", host: "dworker", group: "mp", node_rank: 1,
    dp_start: 0, local_dp: 1, devices: [0], headless: true });
  p.pd_launch.hosts.push("dworker");
  p.pd_launch.stages[0].start.push("dworker");
  assert.throws(() => validateAscendPoolLaunch(p, hardware), /MP master.*http_port|http_port.*MP master/);
  cfg.args.push("--master-port", "29301");
  assert.doesNotThrow(() => validateAscendPoolLaunch(p, hardware));
});
