import assert from "node:assert/strict";
import { test } from "node:test";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { poolLaunchGroups } from "../src/lib/pool-stage-view.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { validatePresets } from "../src/lib/recipe-presets.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const mask = (size) => Array.from({ length: size }, (_, i) => i);
const option = (argv, key) => argv.includes(key) ? argv[argv.indexOf(key) + 1] : undefined;

// Four-host PP group on Prefill, four independent serving ranks on Decode.
function kimi(hardware = "ascend_910c") {
  const recipe = ascendPdRecipe();
  recipe.meta.hardware = { [hardware]: "supported" };
  recipe.variants.default.supported_hardware = [hardware];
  const prefill = [], decode = [];
  for (let i = 0; i < 4; i++) {
    prefill.push({ id: "p" + i, host: "p" + i, group: "prefill_mp", node_rank: i,
      devices: mask(16), dp_start: 0, local_dp: 1, kv_port: 33100, lookup_id: 33101,
      ...(i === 0 ? { http_port: 8000 } : { headless: true }) });
    decode.push({ id: "d" + i, host: "d" + i, devices: mask(16), dp_start: i, local_dp: 1,
      http_port: 8000, kv_port: 33500, lookup_id: 33501,
      env: { HCCL_BUFFSIZE: String(512 + i) }, args: ["--seed", String(10 + i)] });
  }
  const hosts = [...prefill, ...decode].map((i) => i.host);
  recipe.presets = { pool: {
    label: "Kimi pooled PD", hardware, variants: ["default"], strategy: "pd_cluster", router_port: 9000,
    select: { kv_offload: "ascend_store_memcache", pd_router: "ascend", pd_connector: "mooncake_ascend", frontend: "python" },
    pd_launch: { hosts, proxy: { host: "p0", bind: "$HOST_P0" },
      stages: [{ start: prefill.map((i) => i.id), wait: "http_ready" },
        { start: decode.map((i) => i.id), wait: "http_ready" }, { start: ["proxy"] }] },
    env: { MMC_LOCAL_CONFIG_PATH: "/srv/local.ini", PYTHONHASHSEED: "0" },
    roles: {
      prefill: { tp: 4, pp: 4, pcp: 4, parallelism: "tep", args: ["--master-port", "7060"], instances: prefill },
      decode: { tp: 16, dcp: 16, rank_arg: "rank", parallelism: "dep",
        args: ["--data-parallel-address", "$HOST_D0", "--data-parallel-rpc-port", "13389"], instances: decode },
    },
  } };
  return recipe;
}

function direct(recipe, inputs = {}) {
  const p = recipe.presets.pool;
  return resolveCommand(recipe, "default", p.strategy, p.hardware, [], strategies, taxonomy, [], p.pd_launch.hosts.length, null, {},
    p.select.kv_offload, null, "python", "ascend", "http", null, "pool", null, "mooncake_ascend", inputs);
}

// MiniMax-M3.1-Flash §5.4 A3: one Prefill host and four TP4 Decode engines on each of two hosts.
test("MiniMax pool ranks select physical hosts independently of the engine count", () => {
  const recipe = ascendPdRecipe();
  const hardware = "ascend_910c";
  recipe.meta.hardware = { [hardware]: "supported" };
  recipe.variants.default.supported_hardware = [hardware];
  const preset = recipe.presets.ascend_pd;
  preset.hardware = hardware;
  preset.router_port = 19080;
  preset.env = { MOONCAKE_CONFIG_PATH: "/etc/mooncake.json" };
  preset.select.kv_offload = "ascend_store_mooncake";
  preset.pd_launch = { hosts: ["p", "d1", "d2"], proxy: { host: "p" } };
  preset.roles = {
    prefill: { parallelism: "tep", tp: 4, pp: 4, instances: [
      { id: "p", host: "p", devices: mask(16), dp_start: 0, local_dp: 1, http_port: 19100, lookup_id: 37000 },
    ] },
    decode: { parallelism: "dep", tp: 4, rank_arg: "rank", instances: Array.from({ length: 8 }, (_, rank) => ({
      id: "worker" + rank, host: rank < 4 ? "d1" : "d2", dp_start: rank, local_dp: 1,
      devices: mask(4).map((i) => i + 4 * (rank % 4)), http_port: 19200 + rank, lookup_id: 37100 + rank,
    })) },
  };
  const query = new URLSearchParams({ hardware, preset: "ascend_pd" });
  for (const [rank, expectedHost] of [[0, "d1"], [1, "d2"], [99, "d2"]]) {
    query.set("decode_rank", String(rank));
    const { selection, rendering } = resolveSelection(recipe, query, strategies, taxonomy);
    const used = selection.pd.decode.rank;
    assert.equal(rendering.decode.node_commands[used].host, expectedHost);
    const adjusted = selection.adjusted.find((entry) => entry.param === "decode_rank");
    if (rank === 99) {
      assert.equal(adjusted.used, 1);
      assert.match(adjusted.reason, /decode host rank.*0 to 1/);
    } else assert.equal(adjusted, undefined);
  }
});

test("Kimi A3 model-parallel Prefill spans four hosts; only the leader enters the proxy", () => {
  const recipe = kimi();
  const query = new URLSearchParams({ hardware: "ascend_910c", variant: "default", strategy: "pd_cluster", preset: "pool" });
  const { rendering } = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs: { "hosts.p0.address": "192.0.2.10" } });
  assert.equal(rendering.pd_launch.proxy.bind, "$HOST_P0");
  assert.equal(rendering.router.bind, "192.0.2.10");
  assert.equal(rendering.node_count, 8);
  const { prefill, decode } = rendering;
  assert.deepEqual([prefill.dpSize, prefill.poolGpus, prefill.pcp, decode.dpSize, decode.dcp], [1, 64, 4, 4, 16]);
  for (const [i, node] of prefill.node_commands.entries()) {
    const [worker] = node.instances, argv = worker.serve_argv;
    assert.equal(option(argv, "--nnodes"), "4");
    assert.equal(option(argv, "--master-addr"), "192.0.2.10");
    assert.equal(option(argv, "--master-port"), "7060");
    assert.equal(option(argv, "--node-rank"), String(i));
    assert.equal(option(argv, "--prefill-context-parallel-size"), "4");
    assert.equal(argv.includes("--headless"), i > 0);
    assert.equal(argv.includes("--port"), i === 0);
  }
  for (const [i, node] of decode.node_commands.entries()) {
    const [worker] = node.instances;
    assert.equal(option(worker.serve_argv, "--decode-context-parallel-size"), "16");
    assert.equal(option(worker.serve_argv, "--data-parallel-rank"), String(i));
    assert.equal(option(worker.serve_argv, "--seed"), String(10 + i));
    assert.equal(worker.env.HCCL_BUFFSIZE, String(512 + i));
  }
  assert.deepEqual(rendering.router.argv.slice(rendering.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "192.0.2.10", "--prefiller-ports", "8000",
    "--decoder-hosts", "$HOST_D0", "$HOST_D1", "$HOST_D2", "$HOST_D3", "--decoder-ports", "8000", "8000", "8000", "8000",
  ]);
  const groups = poolLaunchGroups(rendering.pd_launch, prefill, decode, rendering.router);
  assert.equal(groups[0].processes.length, 4);
  assert.match(groups[1].hint, /prefill \(p0\)/);
  assert.doesNotMatch(groups[1].hint, /p[123]/);
});

// Kimi-K3.1-Pro §5.3.5: TP1/PP4 Prefill reuses the PCP ranks for DCP.
// https://github.com/vllm-project/vllm-ascend/blob/5da459848/docs/source/tutorials/models/Kimi-K3.1-Pro.md#L1595-L1608
for (const [hardware, width] of [["ascend_910c", 16], ["ascend_950dt_8x", 8]]) {
  test("Kimi §5.3 renders the published Prefill and Decode layout on " + hardware, () => {
    const recipe = kimi(hardware), preset = recipe.presets.pool;
    const { prefill, decode } = preset.roles;
    Object.assign(prefill, { tp: 1, pcp: width, dcp: width });
    Object.assign(decode, { tp: width, dcp: width });
    const layout = {
      prefill: { dp_size: 1, pp_size: 4, tp_size: 1, pcp_size: width, dcp_size: width },
      decode: { dp_size: 4, pp_size: 1, tp_size: width, pcp_size: 1, dcp_size: width },
    };
    delete preset.env.MMC_LOCAL_CONFIG_PATH;
    for (const [role, cfg] of Object.entries(preset.roles)) {
      const usesStore = role === "prefill" || hardware === "ascend_910c";
      const kv_role = role === "prefill" ? "kv_producer" : "kv_consumer";
      const connectors = [{ kv_connector: "MooncakeConnectorV2", kv_role, kv_connector_extra_config: layout }];
      if (usesStore) {
        cfg.env = { MMC_LOCAL_CONFIG_PATH: "/srv/local.ini" };
        connectors.push({ kv_connector: "AscendStoreConnector", kv_role,
          kv_connector_extra_config: { backend: "memcache", use_layerwise: role === "prefill" } });
      }
      cfg.args.push("--kv-transfer-config", JSON.stringify({ kv_connector: "MultiConnector", kv_role,
        kv_connector_extra_config: { connectors } }));
      for (const inst of cfg.instances) {
        inst.devices = mask(width);
        if (!usesStore) delete inst.lookup_id;
      }
    }
    preset.pd_launch.memcache_storage = "dram";
    assert.deepEqual(validatePresets(recipe, taxonomy, ["pd_cluster"], [], strategies.pd_cluster.connectors), []);
    const { rendering } = resolveSelection(recipe, new URLSearchParams({ hardware, preset: "pool" }), strategies, taxonomy);
    for (const [role, cfg] of Object.entries(preset.roles)) {
      assert.equal(rendering[role].node_commands.length, 4);
      for (const { instances: [worker] } of rendering[role].node_commands) {
        const argv = worker.serve_argv;
        assert.equal(Number(option(argv, "--tensor-parallel-size")), cfg.tp);
        assert.equal(Number(option(argv, "--pipeline-parallel-size")), cfg.pp ?? 1);
        assert.equal(Number(option(argv, "--prefill-context-parallel-size") ?? 1), cfg.pcp ?? 1);
        assert.equal(Number(option(argv, "--decode-context-parallel-size")), cfg.dcp);
        const children = JSON.parse(option(argv, "--kv-transfer-config")).kv_connector_extra_config.connectors;
        assert.deepEqual(children[0].kv_connector_extra_config, layout);
        assert.equal(children.some((child) => child.kv_connector === "AscendStoreConnector"),
          role === "prefill" || hardware === "ascend_910c");
      }
    }
  });
}

test("pooled Prefill can reuse the full TP × PCP group for DCP", () => {
  const recipe = kimi();
  recipe.presets.pool.roles.prefill.dcp = 16; // TP4 × PCP4
  const argv = direct(recipe).prefill.node_commands[0].instances[0].serve_argv;
  assert.equal(option(argv, "--decode-context-parallel-size"), "16");
});

test("DeepSeek-V4-Pro 950DT keeps each PP2 prefill replica at DP1", () => {
  // Official §5.3: P0/P1 and P2/P3 are independent TP1/PP2/PCP8
  // replicas. 4 decode hosts each expose 8 TP1 workers, for global DP32.
  const recipe = kimi(), p = recipe.presets.pool;
  p.hardware = "ascend_950dt";
  p.roles.prefill.tp = 1;
  p.roles.prefill.pp = 2;
  p.roles.prefill.pcp = 8;
  p.roles.prefill.args = ["--data-parallel-size", "1"];
  p.roles.prefill.instances.forEach((inst, i) => Object.assign(inst, {
    group: i < 2 ? "replica_a" : "replica_b", node_rank: i % 2, headless: i % 2 !== 0,
    devices: mask(8), http_port: 8000, kv_port: i < 2 ? "30000" : "30200",
  }));
  const d = p.roles.decode;
  d.tp = 1;
  d.dcp = 1;
  d.args = ["--data-parallel-address", "$HOST_D0", "--data-parallel-rpc-port", "12321"];
  d.instances = d.instances.flatMap((inst, i) => mask(8).map((j) => ({
    ...inst, id: "d" + i + "r" + j, devices: [j], dp_start: i * 8 + j,
    http_port: 8000 + j, kv_port: "30100", lookup_id: 0,
  })));
  p.pd_launch.stages[1].start = d.instances.map((i) => i.id);
  const result = direct(recipe);
  assert.equal(result.prefill.dpSize, 1);
  assert.equal(result.decode.dpSize, 32);
  for (const [index, node] of result.prefill.node_commands.entries()) {
    const argv = node.instances[0].serve_argv;
    assert.equal(option(argv, "--data-parallel-size") ?? "1", "1");
    assert.equal(option(argv, "--master-addr"), index < 2 ? "$HOST_P0" : "$HOST_P2");
    const connector = JSON.parse(option(argv, "--kv-transfer-config")).kv_connector_extra_config.connectors[0];
    assert.equal(connector.kv_connector_extra_config.prefill.dp_size, 1);
    assert.equal(connector.kv_connector_extra_config.decode.dp_size, 32);
  }
  const router = result.router.argv;
  assert.deepEqual(router.slice(router.indexOf("--prefiller-hosts") + 1, router.indexOf("--prefiller-ports")), ["$HOST_P0", "$HOST_P2"]);
  assert.equal(router.length - router.indexOf("--decoder-ports") - 1, 32);
});

test("internal DP serves only the head; native multi-port serves each local rank", () => {
  const recipe = kimi(), d = recipe.presets.pool.roles.decode;
  // Step-5-Preview §5.3: each Decode node runs local DP2 / TP4. D0
  // exposes one API, while D1–D3 are headless and join the same DP group.
  d.data_parallel_lb = "internal";
  d.rank_arg = "start_rank";
  d.tp = 4;
  d.dcp = 1;
  d.instances.forEach((inst, i) => Object.assign(inst, { dp_start: 2 * i, local_dp: 2, devices: mask(8), headless: i !== 0 }));
  let result = direct(recipe);
  for (const [i, node] of result.decode.node_commands.entries()) {
    const argv = node.instances[0].serve_argv;
    assert.equal(option(argv, "--data-parallel-start-rank"), i === 0 ? undefined : String(i * 2));
    assert.equal(option(argv, "--data-parallel-size-local"), "2");
  }
  assert.deepEqual(result.router.argv.slice(-4), ["--decoder-hosts", "$HOST_D0", "--decoder-ports", "8000"]);

  delete d.data_parallel_lb;
  d.instances.forEach((inst) => Object.assign(inst, { headless: false, http_ports: [8000, 8001] }));
  result = direct(recipe);
  assert.deepEqual(result.router.argv.slice(-9), ["--decoder-ports", "8000", "8001", "8000", "8001", "8000", "8001", "8000", "8001"]);
  const a = result.decode.node_commands[2].instances[0].serve_argv;
  assert.ok(a.includes("--data-parallel-multi-port-external-lb"));
  assert.equal(option(a, "--data-parallel-start-rank"), "4");
  const groups = poolLaunchGroups(result.pdLaunch, result.prefill, result.decode, result.router);
  assert.match(groups.at(-1).hint, /decode HTTP endpoints/);
});

test("invalid groups, actual endpoint readiness, DCP, and proxy bind fail before launch", () => {
  for (const [change, error] of [
    [(p) => { p.roles.prefill.instances[3].node_rank = 1; }, /group/],
    [(p) => { p.roles.prefill.instances[1].devices = [0, 1]; }, /devices/],
    [(p) => { p.roles.prefill.instances[1].headless = false; }, /headless/],
    [(p) => { p.roles.prefill.instances[1].args = ["--master-port", "7061"]; }, /rendezvous/],
    [(p) => { p.roles.prefill.instances[1].args = ["--master-addr", "$HOST_P1"]; }, /rendezvous/],
    [(p) => { p.roles.decode.instances[2].args.push("--data-parallel-rpc-port", "13388"); }, /rendezvous/],
    [(p) => { p.roles.decode.instances[2].args.push("-dpa", "$HOST_D2"); }, /rendezvous/],
    [(p) => { p.pd_launch.stages[0].wait = { http_ready: ["p1"] }; }, /readiness/],
    [(p) => {
      p.roles.prefill.rank_arg = "rank";
      for (const [i, inst] of p.roles.prefill.instances.entries()) {
        inst.group = i < 2 ? "a" : "b";
        inst.node_rank = i % 2;
        inst.dp_start = Math.floor(i / 2);
        inst.headless = i % 2 !== 0;
        inst.http_port = 8000;
      }
      p.roles.prefill.pp = 2;
    }, /DP1/],
    [(p) => {
      const cfg = p.roles.prefill;
      cfg.instances = [{ id: "p0", host: "p0", devices: mask(16), dp_start: 0, local_dp: 2,
        http_port: 8000, http_ports: [8000,8001], kv_port: 33100, lookup_id: 33101 }];
      cfg.pp = 1;
      cfg.pcp = 2;
    }, /multi-port/],
    [(p) => { p.roles.decode.dcp = 3; }, /DCP/],
    [(p) => { p.roles.prefill.dcp = 2; }, /DCP/], // divides TP4 but is neither PCP4 nor TP × PCP
    [(p) => { p.select.dcp = 8; }, /dcp/],
    [(p) => { p.pd_launch.proxy.bind = "$HOST_UNKNOWN"; }, /bind/],
  ]) {
    const recipe = kimi();
    change(recipe.presets.pool);
    assert.throws(() => direct(recipe), error);
  }
});
