import assert from "node:assert/strict";
import { test } from "node:test";
import { IncompatibleDecodeTp, resolveCommand } from "../src/lib/command-synthesis.js";
import { stepPdNodes } from "../src/lib/pd-decode-selection.js";
import { renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();

function fixture(hardware, nodes = 1) {
  return {
    hf_id: "test/Ascend-PD", model: { model_id: "test/Ascend-PD-W8A8", architecture: "moe" },
    meta: { hardware: { [hardware]: "supported" } },
    variants: { default: { precision: "int8", vram_minimum_gb: 64, supported_hardware: [hardware] } },
    compatible_strategies: ["single_node_tp", "multi_node_dep", "pd_cluster"],
    presets: { ascend_pd: {
      hardware, strategy: "pd_cluster", select: { pd_router: "ascend", pd_connector: "mooncake_ascend" },
      args: ["--port", "7100", "--data-parallel-rpc-port", "12321"],
      json_args: { "--kv-transfer-config": { kv_connector: "MooncakeHybridConnector" } },
      roles: {
        prefill: { nodes, parallelism: "dep", tp: 1, pcp: 4 },
        decode: { nodes: 1, parallelism: "dep", tp: 1 },
      },
    } },
  };
}

function render(r) {
  const p = r.presets.ascend_pd;
  return renderCommand(r, "default", "pd_cluster", p.hardware, 2, [], strategies, taxonomy,
    p.roles, null, "ascend_pd", undefined, true);
}

function option(argv, flag) {
  const index = argv.indexOf(flag);
  assert.notEqual(index, -1, flag);
  return argv[index + 1];
}

test("direct Ascend PD adds workers only to the opted-in preset's proxy", () => {
  const recipe = fixture("ascend_910c");
  const baseline = render(recipe);
  assert.ok(!baseline.router.argv.includes("--workers"));
  const preset = recipe.presets.ascend_pd;
  preset.router_workers = 4;
  const { router, prefill, decode } = render(recipe);
  assert.deepEqual(router.argv, [...baseline.router.argv, "--workers", "4"]);
  assert.equal(router.command, baseline.router.command + " --workers 4");
  assert.equal(router.dockerCommand, baseline.router.dockerCommand + " --workers 4");
  assert.deepEqual(prefill, baseline.prefill);
  assert.deepEqual(decode, baseline.decode);
  for (const count of [0, -1, 1.5, "4", Number.MAX_SAFE_INTEGER + 1]) {
    preset.router_workers = count;
    assert.throws(() => render(recipe), /router_workers/);
  }
});

test("a dedicated PCP role can pin devices while the other role inherits its host mask", () => {
  const recipe = fixture("ascend_910c", 2);
  const roles = recipe.presets.ascend_pd.roles;
  roles.prefill.devices = [0, 2, 4, 6, 8, 10, 12, 14];
  const { prefill, decode } = render(recipe);
  assert.equal(prefill.dpLocal, 2);
  assert.equal(prefill.dpSize, 4);
  for (const node of prefill.node_commands) {
    assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, roles.prefill.devices.join(","));
    assert.ok(node.docker_argv.includes(`ASCEND_RT_VISIBLE_DEVICES=${roles.prefill.devices.join(",")}`));
    assert.ok(!node.docker_argv.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
  }
  assert.equal(decode.devices, undefined);
  assert.ok(decode.docker_argv.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
});

test("Ascend PCP emits one standard multi-port launch per node and advertises the same layout to its peers", () => {
  for (const [hw, devices] of [["ascend_910b", 8], ["ascend_910c", 16]]) {
    const r = render(fixture(hw, 2));
    const local = devices / 4;
    for (const [name, role, count, kvRole] of [
      ["prefill", r.prefill, local, "kv_producer"], ["decode", r.decode, devices, "kv_consumer"],
    ]) {
      assert.equal(role.node_commands.length, name === "prefill" ? 2 : 1);
      for (const node of role.node_commands) {
        const argv = node.argv;
        assert.deepEqual(argv.slice(0, 3), ["vllm", "serve", "test/Ascend-PD-W8A8"]);
        assert.match(node.command, /^vllm serve /);
        assert.ok(argv.includes("--data-parallel-multi-port-external-lb"));
        assert.equal(option(argv, "--data-parallel-size-local"), String(count));
        assert.equal(option(argv, "--data-parallel-size"), String(role.nodes * count));
        assert.equal(option(argv, "--data-parallel-start-rank"), String(node.node_rank * count));
        assert.equal(node.rank_commands, undefined);
        assert.equal(node.env.ASCEND_RT_VISIBLE_DEVICES, undefined);
        assert.ok(node.docker_argv.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
        assert.ok(node.docker_command.includes("--env=ASCEND_RT_VISIBLE_DEVICES"));
        const config = JSON.parse(option(argv, "--kv-transfer-config"));
        assert.equal(config.kv_connector, "MooncakeHybridConnector");
        assert.equal(config.kv_role, kvRole);
        assert.equal(config.kv_connector_extra_config.prefill.dp_size, 2 * local);
        assert.equal(config.kv_connector_extra_config.decode.dp_size, devices);
      }
      const ports = r.router.argv.indexOf(name === "prefill" ? "--prefiller-ports" : "--decoder-ports") + 1;
      assert.deepEqual(r.router.argv.slice(ports, ports + role.nodes * count),
        Array.from({ length: role.nodes * count }, (_, i) => String(7100 + i % count)));
    }
    assert.equal(option(r.prefill.argv, "--prefill-context-parallel-size"), "4");
    assert.ok(!r.decode.argv.includes("--prefill-context-parallel-size"));
  }
});

test("the selected PCP preset keeps its frontend, router and transfer path in shared links and Markdown", () => {
  const r = fixture("ascend_910c");
  r.presets.ascend_pd.roles.prefill.env = { ASCEND_RT_VISIBLE_DEVICES: "15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0" };
  const query = new URLSearchParams({ hardware: "ascend_910c", strategy: "pd_cluster", preset: "ascend_pd",
    prefill_mode: "tp", frontend: "rust", pd_router: "vllm", pd_connector: "nixl", kv_offload: "simple" });
  const resolved = resolveSelection(r, query, strategies, taxonomy);
  const { rendering, selection } = resolved;
  for (const [param, used] of Object.entries({
    prefill_mode: "dep", frontend: "python", pd_router: "ascend", pd_connector: "mooncake_ascend", kv_offload: "off",
  })) assert.ok(selection.adjusted.some((item) => item.param === param && item.used === used), param);
  assert.equal(rendering.prefill.env.ASCEND_RT_VISIBLE_DEVICES, r.presets.ascend_pd.roles.prefill.env.ASCEND_RT_VISIBLE_DEVICES);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const markdown = selectionMarkdown(r, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(markdown.includes(rendering.prefill.command));
  assert.ok(markdown.includes(rendering.decode.command));
  assert.ok(markdown.includes(rendering.router.command));
  assert.doesNotMatch(markdown, /ASCEND_PCP_LOCAL_RANK|bash -c|launch_online_dp/);
  // The offload selector cannot add a tier to the preset's transfer path.
  r.presets.ascend_pd.select.kv_offload = "simple";
  assert.throws(() => render(r), /Additional KV offload is unavailable/);
  query.delete("kv_offload");
  const fallback = resolveSelection(r, query, strategies, taxonomy);
  assert.deepEqual(fallback.rendering.prefill.argv, rendering.prefill.argv);
  assert.match(fallback.selection.adjusted.find((a) => a.param === "kv_offload").reason, /Ascend PCP transfer configuration/);
});

test("the single-endpoint A2 internal-DP layout keeps its explicit device mask", () => {
  const recipe = fixture("ascend_910b");
  const { prefill, decode } = recipe.presets.ascend_pd.roles;
  delete prefill.pcp;
  prefill.data_parallel_lb = decode.data_parallel_lb = "internal";
  const rendered = render(recipe);
  for (const worker of [rendered.prefill, rendered.decode]) {
    assert.equal(worker.env.ASCEND_RT_VISIBLE_DEVICES, "0,1,2,3,4,5,6,7");
    assert.doesNotMatch(worker.docker_command, /--env=ASCEND_RT_VISIBLE_DEVICES/);
  }
});

test("Ascend PCP links keep Decode modes compatible with the final connector and pool width", () => {
  const r = fixture("ascend_910c");
  r.compatible_strategies.push("multi_node_tep");
  const preset = r.presets.ascend_pd;
  const query = new URLSearchParams({ hardware: preset.hardware, strategy: "pd_cluster", preset: "ascend_pd" });
  const select = (mode) => {
    query.set("decode_mode", mode);
    return resolveSelection(r, query, strategies, taxonomy);
  };
  const baseline = select("dep");
  assert.ok(select("unknown").selection.adjusted.every(({ reason }) => !reason.includes("MooncakeHybridConnector")));
  for (const mode of ["tp", "tep"]) {
    const resolved = select(mode);
    const { rendering, selection } = resolved;
    assert.deepEqual(rendering, baseline.rendering);
    assert.equal(selection.pd.decode.parallelism, "dep");
    const reason = "incompatible with MooncakeHybridConnector because Decode TP exceeds Prefill TP";
    assert.deepEqual(selection.adjusted, [{ param: "decode_mode", requested: mode, used: "dep", reason }]);
    const page = "https://recipes.vllm.ai/test/Ascend-PD";
    const markdown = selectionMarkdown(r, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
    assert.ok(markdown.includes(`requested \`decode_mode=${mode}\` is ${reason}; rendered \`dep\` instead.`));
    const pools = { prefill: preset.roles.prefill, decode: { nodes: 1, parallelism: mode } };
    assert.throws(
      () => resolveCommand(r, "default", "pd_cluster", preset.hardware, [], strategies, taxonomy,
        [], 2, pools, {}, null, null, "python", "ascend", "http", null, "ascend_pd", undefined, "mooncake_ascend"),
      IncompatibleDecodeTp,
    );
  }
  // A narrow explicit TP remains usable at its declared node count.
  preset.roles.decode.parallelism = "tp";
  assert.equal(select("tp").rendering.decode.tp, 1);
  assert.equal(select("tep").selection.pd.decode.parallelism, "tp");
  query.set("decode_nodes", "2");
  assert.equal(select("tp").rendering.decode.parallelism, "dep");
  // Unlike Hybrid, V2 permits the wider Decode pool.
  preset.json_args["--kv-transfer-config"].kv_connector = "MooncakeConnectorV2";
  for (const mode of ["tp", "tep"]) {
    const { rendering, selection } = select(mode);
    assert.equal(rendering.decode.parallelism, mode);
    assert.equal(rendering.decode.tp, 32);
    assert.deepEqual(selection.adjusted, []);
  }
  preset.json_args["--kv-transfer-config"].kv_connector = "MooncakeHybridConnector";
  delete preset.roles.decode.tp;
  assert.throws(() => render(r), /Prefill TP >= Decode TP/);
});

test("Ascend PCP validates the final connector and addresses after preset edits", () => {
  const recipe = fixture("ascend_910c");
  const preset = recipe.presets.ascend_pd;
  preset.roles.decode.json_args = { "--kv-transfer-config": { kv_connector_extra_config: { prefill: { dp_size: 16 } } } };
  assert.throws(() => render(recipe), /must match the role topology/);
  preset.roles.decode.json_args = { "--kv-transfer-config": { kv_connector: "MultiConnector",
    kv_connector_extra_config: { connectors: [{ kv_connector: "MooncakeHybridConnector", kv_role: "kv_consumer" }] } } };
  assert.throws(() => render(recipe), /MultiConnector requires MooncakeConnectorV2 first/);
  delete preset.roles.decode.json_args;
  preset.roles.prefill.args = ["--port", "65535"];
  assert.throws(() => render(recipe), /HTTP ports/);
  preset.roles.prefill.args = ["-dpp=12345"];
  const argv = render(recipe).prefill.argv;
  assert.equal(argv.filter((arg) => arg === "--data-parallel-rpc-port").length, 1);
  assert.equal(option(argv, "--data-parallel-rpc-port"), "12345");
  preset.roles.prefill.args = ["--data-parallel-rank", "0"];
  assert.throws(() => render(recipe), /conflict with the selected DP mode/);
});

function multi(kvRole, ...connectors) {
  return { kv_connector: "MultiConnector", kv_role: kvRole, kv_connector_extra_config: { connectors } };
}

test("Kimi A3 and A5 EP64 PCP presets retain their V2 transfer and Decode offload settings", () => {
  for (const [hardware, pcp, decodeNodes, decodeTp] of [
    ["ascend_910c", 16, 4, 16], ["ascend_950dt", 8, 8, 1],
  ]) {
    const r = fixture(hardware);
    r.compatible_strategies.push("multi_node_tp");
    const preset = r.presets.ascend_pd;
    delete preset.json_args;
    const producer = { kv_connector: "MooncakeConnectorV2", kv_role: "kv_producer", kv_port: 33100 };
    const consumer = { kv_connector: "MooncakeConnectorV2", kv_role: "kv_consumer", kv_port: 33500 };
    const offload = { kv_connector: "PreemptOffloadConnector", kv_role: "kv_consumer",
      kv_connector_extra_config: { cpu_bytes_to_use: 1024 } };
    const a3 = hardware === "ascend_910c";
    const p = a3 ? multi("kv_producer", producer) : producer;
    const d = a3 ? multi("kv_consumer", consumer) : multi("kv_consumer", consumer, offload);
    preset.roles.prefill = { nodes: 4, parallelism: "tp", tp: 1, pp: 4, pcp,
      args: ["--decode-context-parallel-size", String(pcp), "--kv-transfer-config", JSON.stringify(p)] };
    preset.roles.decode = { nodes: decodeNodes, parallelism: "dep", tp: decodeTp,
      args: ["--decode-context-parallel-size", String(decodeTp), "--kv-transfer-config", JSON.stringify(d)] };
    const { prefill, decode } = render(r);
    const peers = {
      prefill: { dp_size: 1, pp_size: 4, tp_size: 1, pcp_size: pcp, dcp_size: pcp },
      decode: { dp_size: a3 ? 4 : 64, pp_size: 1, tp_size: decodeTp, pcp_size: 1, dcp_size: decodeTp },
    };
    for (const [role, input] of [[prefill, p], [decode, d]]) {
      const expected = structuredClone(input);
      const transfer = expected.kv_connector === "MultiConnector" ? expected.kv_connector_extra_config.connectors[0] : expected;
      transfer.kv_connector_extra_config = peers;
      for (const node of role.node_commands) {
        assert.deepEqual(JSON.parse(option(node.argv, "--kv-transfer-config")), expected);
        assert.deepEqual(JSON.parse(option(node.docker_argv, "--kv-transfer-config")), expected);
      }
    }
  }
});

test("Ascend PCP rejects incompatible wrapper roles and unsupported connector combinations", () => {
  const r = fixture("ascend_950dt");
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  const p = { kv_connector: "MooncakeConnectorV2", kv_role: "kv_producer" };
  const d = { kv_connector: "MooncakeConnectorV2", kv_role: "kv_consumer" };
  const offload = { kv_connector: "PreemptOffloadConnector", kv_role: "kv_consumer" };
  for (const [role, config, expected] of [
    ["prefill", multi("kv_consumer", p), /kv_role=kv_producer/],
    ["decode", multi("kv_consumer", p), /kv_role=kv_consumer/],
    ["decode", multi("kv_consumer", d, { ...offload, kv_role: "kv_both" }), /kv_role=kv_consumer/],
    ["prefill", multi("kv_producer", p, offload), /optional PreemptOffloadConnector on Decode/],
    ["decode", multi("kv_consumer", offload, d), /MooncakeConnectorV2 first/],
    ["decode", multi("kv_consumer", d, { ...offload, kv_connector: "SimpleCPUOffloadConnector" }), /PreemptOffloadConnector/],
    ["decode", multi("kv_consumer", d, offload, offload), /PreemptOffloadConnector/],
  ]) {
    preset.roles[role].args = ["--kv-transfer-config", JSON.stringify(config)];
    assert.throws(() => render(r), expected);
    delete preset.roles[role].args;
  }
});

test("Ascend TP and TEP Prefill renders four PP+PCP nodes and one serving head", () => {
  for (const [hardware, mode, tp, pcp, decodeTp, partition] of [
    ["ascend_910c", "tp", 4, 4, 16, "25,25,24,19"],
    ["ascend_950dt", "tep", 1, 8, 8, "24,24,24,21"],
  ]) {
    const r = fixture(hardware);
    r.compatible_strategies.push("multi_node_tp", "multi_node_tep");
    const preset = r.presets.ascend_pd;
    delete preset.json_args;
    preset.roles.prefill = { nodes: 4, parallelism: mode, tp, pp: 4, pcp,
      args: ["--master-port", "29501"], env: { VLLM_PP_LAYER_PARTITION: partition, VLLM_HOST_IP: "$PREFILL_NODE_1" } };
    preset.roles.decode = { nodes: 4, parallelism: "dep", tp: decodeTp,
      args: ["--port", "7200", "--decode-context-parallel-size", String(decodeTp)] };
    const { prefill, decode, router } = render(r);
    assert.equal(prefill.node_commands.length, 4);
    for (const node of prefill.node_commands) {
      assert.equal(option(node.argv, "--tensor-parallel-size"), String(tp));
      assert.equal(option(node.argv, "--pipeline-parallel-size"), "4");
      assert.equal(option(node.argv, "--prefill-context-parallel-size"), String(pcp));
      assert.equal(option(node.argv, "--nnodes"), "4");
      assert.equal(option(node.argv, "--node-rank"), String(node.node_rank));
      assert.equal(option(node.argv, "--master-addr"), "$PREFILL_NODE_1");
      assert.equal(option(node.argv, "--master-port"), "29501");
      assert.equal(node.argv.includes("--headless"), node.node_rank > 0);
      assert.equal(node.docker_argv.includes("--headless"), node.node_rank > 0);
      assert.equal(node.env.VLLM_PP_LAYER_PARTITION, partition);
      assert.equal(node.env.VLLM_HOST_IP, `$PREFILL_NODE_${node.node_rank + 1}`);
    }
    for (const node of [...prefill.node_commands, ...decode.node_commands]) {
      const kv = JSON.parse(option(node.argv, "--kv-transfer-config"));
      assert.equal(kv.kv_connector, "MooncakeConnectorV2");
      assert.deepEqual(kv.kv_connector_extra_config, {
        prefill: { dp_size: 1, tp_size: tp, pp_size: 4, pcp_size: pcp, dcp_size: 1 },
        decode: { dp_size: 4, tp_size: decodeTp, pp_size: 1, pcp_size: 1, dcp_size: decodeTp },
      });
    }
    assert.deepEqual(router.argv.slice(router.argv.indexOf("--prefiller-hosts")), [
      "--prefiller-hosts", "$PREFILL_NODE_1", "--prefiller-ports", "7100", "--decoder-hosts",
      "$DECODE_NODE_1", "$DECODE_NODE_2", "$DECODE_NODE_3", "$DECODE_NODE_4",
      "--decoder-ports", "7200", "7200", "7200", "7200",
    ]);
    const query = new URLSearchParams({ hardware, strategy: "pd_cluster", preset: "ascend_pd", prefill_mode: "dep", prefill_rank: "3" });
    const resolved = resolveSelection(r, query, strategies, taxonomy);
    assert.equal(resolved.selection.pd.prefill.parallelism, mode);
    assert.deepEqual(resolved.rendering.prefill.argv, prefill.node_commands[3].argv);
    const url = "https://recipes.vllm.ai/test/Ascend-PD";
    const md = selectionMarkdown(r, resolved, { strategies, taxonomy, urls: { page: url, json: `${url}.json` } });
    assert.match(md, /PP[ =]4/);
    assert.match(md, /\$PREFILL_NODE_4 \(node rank 3\)/);
    preset.json_args = { "--kv-transfer-config": { kv_connector: "MooncakeHybridConnector" } };
    assert.throws(() => render(r), /MooncakeHybridConnector cannot combine PP and PCP/);
  }
});

test("one structured DP group can span four nodes with PP, PCP and TP on every replica", () => {
  const r = fixture("ascend_910c");
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  preset.roles.prefill = { nodes: 4, parallelism: "dep", dp: 2, pp: 2, pcp: 2, tp: 2, devices: [0, 1, 2, 3] };
  preset.roles.decode = { nodes: 2, parallelism: "dep", dp: 2, tp: 16, args: ["--port", "7200"] };
  for (const lb of ["external", "internal"]) {
    preset.roles.prefill.data_parallel_lb = lb;
    const { prefill, router } = render(r);
    assert.deepEqual(prefill.instance_topology, { dp: 2, pp: 2, pcp: 2, tp: 2,
      dpLocal: 1, nodesPerReplica: 2, devicesPerReplica: 8, devicesPerNodeUsed: 4 });
    for (const node of prefill.node_commands) {
      const rank = node.node_rank;
      assert.equal(option(node.argv, "--data-parallel-size"), "2");
      assert.equal(option(node.argv, "--data-parallel-size-local"), "1");
      assert.equal(option(node.argv, "--nnodes"), "4");
      assert.equal(option(node.argv, "--node-rank"), String(rank));
      assert.equal(option(node.argv, "--master-addr"), "$PREFILL_NODE_1");
      assert.equal(option(node.argv, "--data-parallel-address"), "$PREFILL_NODE_1");
      assert.equal(node.argv.includes("--headless"), lb === "external" ? rank % 2 !== 0 : rank > 0);
      if (lb === "external") {
        assert.ok(node.argv.includes("--data-parallel-external-lb"));
        assert.equal(option(node.argv, "--data-parallel-rank"), String(Math.floor(rank / 2)));
      } else if (rank > 0) {
        assert.equal(option(node.argv, "--data-parallel-start-rank"), String(Math.floor(rank / 2)));
      } else {
        assert.ok(!node.argv.includes("--data-parallel-start-rank"));
      }
    }
    assert.deepEqual(router.argv.slice(router.argv.indexOf("--prefiller-hosts") + 1, router.argv.indexOf("--prefiller-ports")),
      lb === "external" ? ["$PREFILL_NODE_1", "$PREFILL_NODE_3"] : ["$PREFILL_NODE_1"]);
  }
  preset.roles.prefill.args = ["-n=2"];
  assert.throws(() => render(r), /launch flags conflict with the structured pool topology/);
  preset.roles.prefill.args = ["--device-ids=0,1"];
  assert.throws(() => render(r), /PD prefill: --device-ids must supply at least 4 distinct/);
  preset.roles.prefill.args = ["--device-ids", "1,0,2,3"];
  assert.throws(() => render(r), /conflicts with the role's ordered device list/);
  delete preset.roles.prefill.args;
  r.model.architecture = "dense";
  assert.throws(() => render(r), /dense DP replica spanning hosts/);
  r.model.architecture = "moe";
  preset.roles.prefill.devices = [0, 1, 2];
  assert.throws(() => render(r), /exceeds the capacity/);
});

test("independent four-axis Prefill instances export every rank and route each replica head", () => {
  const hardware = "ascend_910c";
  const r = fixture(hardware);
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  preset.roles.prefill = {
    nodes: 4, parallelism: "dep", dp: 2, pp: 2, pcp: 2, tp: 2, data_parallel_lb: "external",
    instances: [{ engine_id: "P-east" }, { engine_id: "P-west", args: ["--port", "7110"] }],
  };
  preset.roles.decode = { nodes: 2, parallelism: "dep", dp: 2, tp: 16, args: ["--port", "7200"] };
  const query = new URLSearchParams({ hardware, strategy: "pd_cluster", preset: "ascend_pd",
    prefill_instance: "1", prefill_rank: "3" });
  const resolved = resolveSelection(r, query, strategies, taxonomy);
  const { prefill, router, node_count } = resolved.rendering;
  assert.equal(node_count, 10);
  assert.deepEqual(resolved.selection.adjusted, []);
  assert.equal(prefill.current_instance, 1);
  assert.equal(prefill.currentNode, 3);
  assert.deepEqual(prefill.argv, prefill.instances[1].node_commands[3].argv);
  assert.deepEqual(prefill.node_commands, prefill.instances[1].node_commands);
  assert.deepEqual(prefill.instance_topology, { dp: 2, pp: 2, pcp: 2, tp: 2,
    dpLocal: 1, nodesPerReplica: 2, devicesPerReplica: 8, devicesPerNodeUsed: 4 });
  assert.deepEqual(prefill.instances.map((group) => group.engine_id), ["P-east", "P-west"]);
  for (const [i, group] of prefill.instances.entries()) {
    assert.equal(group.node_commands.length, 4);
    for (const [rank, node] of group.node_commands.entries()) {
      assert.equal(option(node.argv, "--node-rank"), String(rank));
      assert.equal(option(node.argv, "--master-addr"), `$PREFILL_NODE_${i * 4 + 1}`);
      const kv = JSON.parse(option(node.argv, "--kv-transfer-config"));
      assert.equal(kv.engine_id, group.engine_id);
      assert.deepEqual(kv.kv_connector_extra_config, {
        prefill: { dp_size: 2, pp_size: 2, pcp_size: 2, tp_size: 2, dcp_size: 1 },
        decode: { dp_size: 2, pp_size: 1, pcp_size: 1, tp_size: 16, dcp_size: 1 },
      });
    }
  }
  assert.deepEqual(router.argv.slice(router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$PREFILL_NODE_1", "$PREFILL_NODE_3", "$PREFILL_NODE_5", "$PREFILL_NODE_7",
    "--prefiller-ports", "7100", "7100", "7110", "7110", "--decoder-hosts", "$DECODE_NODE_1", "$DECODE_NODE_2",
    "--decoder-ports", "7200", "7200",
  ]);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(r, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.match(md, /DP=2 · PP=2 · PCP=2 · TP=2/);
  assert.match(md, /Instance 2 · engine_id "P-west"[\s\S]*?\$PREFILL_NODE_8 \(node rank 3\)/);
});

test("shared internal PD supports four-rank Decode and two local PP replicas on Prefill", () => {
  const r = fixture("ascend_910c");
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  preset.shared_node = true;
  preset.args = ["--port", "7100"];
  preset.roles.prefill = { nodes: 1, parallelism: "dep", dp: 2, pp: 2, tp: 2, data_parallel_lb: "internal" };
  preset.roles.decode = { nodes: 1, parallelism: "dep", dp: 4, tp: 2, data_parallel_lb: "internal", args: ["--port", "7200"] };
  const { prefill, decode, router } = render(r);
  assert.equal(prefill.env.ASCEND_RT_VISIBLE_DEVICES, "0,1,2,3,4,5,6,7");
  assert.equal(decode.env.ASCEND_RT_VISIBLE_DEVICES, "8,9,10,11,12,13,14,15");
  assert.equal(option(prefill.argv, "--pipeline-parallel-size"), "2");
  assert.equal(option(prefill.argv, "--data-parallel-size-local"), "2");
  assert.equal(option(decode.argv, "--data-parallel-size-local"), "4");
  assert.deepEqual(router.argv.slice(router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$PD_WORKER_HOST", "--prefiller-ports", "7100",
    "--decoder-hosts", "$PD_WORKER_HOST", "--decoder-ports", "7200",
  ]);
  preset.roles.decode.json_args = { "--kv-transfer-config": { kv_connector_extra_config: { prefill: { dp_size: 1 } } } };
  assert.throws(() => render(r), /prefill dp_size must match the role topology/);
  delete preset.roles.decode.json_args;
  preset.roles.decode.args.push("-dcp=3");
  assert.throws(() => render(r), /DCP 3 is incompatible with TP 2 and PCP 1/);
});

test("interactive PD resizing restores only incompatible counts and keeps valid selections", () => {
  const hardware = "ascend_950dt";
  const r = fixture(hardware);
  r.compatible_strategies.push("multi_node_tp");
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  preset.roles.prefill = { nodes: 4, parallelism: "tp", pp: 4, pcp: 8, tp: 1 };
  preset.roles.decode = { nodes: 4, parallelism: "dep", dp: 4, tp: 4 };
  const query = new URLSearchParams({ hardware, strategy: "pd_cluster", preset: "ascend_pd",
    prefill_nodes: "2", prefill_rank: "6", decode_nodes: "2", decode_rank: "1" });
  const pick = () => resolveSelection(r, query, strategies, taxonomy);
  const first = pick();
  assert.equal(first.rendering.prefill.node_commands.length, 4);
  assert.equal(first.rendering.prefill.currentNode, 3);
  assert.equal(first.rendering.decode.nodes, 2);
  assert.equal(first.rendering.decode.currentNode, 1);
  assert.deepEqual(first.selection.adjusted.map(({ param, used }) => [param, used]),
    [["prefill_nodes", 4], ["prefill_rank", 3]]);

  query.set("decode_nodes", "3"); // Invalid for four DP replicas: both roles must fall back.
  const both = pick();
  assert.equal(both.rendering.decode.node_commands.length, 4);
  assert.equal(both.rendering.decode.currentNode, 1);
  assert.equal(both.selection.adjusted.filter(({ param }) => param === "decode_nodes").length, 1);

  query.set("prefill_nodes", "8");
  query.set("decode_nodes", "2");
  const valid = pick();
  assert.deepEqual([valid.rendering.prefill.nodes, valid.rendering.prefill.currentNode], [8, 6]);
  assert.deepEqual(valid.selection.adjusted, []);

  const wrongPools = { prefill: { nodes: 2 }, decode: { nodes: 4 } };
  assert.throws(() => renderCommand(r, "default", "pd_cluster", hardware, 4, [], strategies, taxonomy,
    wrongPools, null, "ascend_pd", undefined, true), /positive integer layout/);
  preset.roles.prefill.nodes = 2;
  query.set("prefill_nodes", "3");
  assert.equal(pick().rendering, null); // A broken authored layout cannot rescue an invalid selection.
});

test("the PD node stepper skips unplaceable counts in both directions", () => {
  const hardware = "ascend_950dt";
  const r = fixture(hardware);
  const preset = r.presets.ascend_pd;
  delete preset.json_args;
  preset.roles.decode = { nodes: 4, parallelism: "dep", dp: 4, tp: 4 };
  const step = (nodes, direction, minNodes = 1) => {
    const pools = { prefill: preset.roles.prefill, decode: { ...preset.roles.decode, nodes, rank: 1 } };
    return stepPdNodes(pools, "decode", direction, minNodes, (candidate) => {
      assert.equal(candidate.prefill, pools.prefill);
      assert.equal(candidate.decode.rank, 0);
      return resolveCommand(r, "default", "pd_cluster", hardware, [], strategies, taxonomy,
        [], 2, candidate, {}, null, null, "python", "ascend", "http", null, "ascend_pd", null, "mooncake_ascend");
    });
  };
  assert.equal(step(4, 1), 8);
  assert.equal(step(8, -1), 4);
  assert.equal(step(4, -1, 4), 4);
  assert.equal(step(2, -1), 2);
  assert.equal(step(16, 1), 16);
});
