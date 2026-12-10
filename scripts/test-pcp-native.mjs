import assert from "node:assert/strict";
import { test } from "node:test";
import Ajv from "ajv";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { resolveInstanceTopology } from "../src/lib/instance-topology.js";
import { applyOverlay, resolveScope } from "../src/lib/overlay-merge.js";
import { validatePresets } from "../src/lib/recipe-presets.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { renderCommand } from "../src/lib/recipe-render.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const recipe = {
  hf_id: "example/pcp",
  model: { model_id: "example/pcp" },
  compatible_strategies: ["single_node_tp", "multi_node_tp"],
  variants: { default: { precision: "bf16", vram_minimum_gb: 150 } },
  presets: {
    h100: { label: "PCP", hardware: "h100", strategy: "single_node_tp", pcp: 4,
      points: { one: { label: "Off", pcp: 1 }, two: { label: "Two ranks", tp: 2, pcp: 2 } } },
    // Native TP1 × PCP8 × DCP8 on two four-GPU nodes, as in the
    // source-owned Mistral-Large-4-1T-A52B gb300_pcp8_dcp8 preset.
    gb300: { label: "PCP", hardware: "gb300", strategy: "multi_node_tp", tp: 1, pcp: 8,
      args: ["--decode-context-parallel-size", "8", "--enable-expert-parallel"] },
  },
};
const run = (r, hw, strategy = "single_node_tp", nodes = 1, preset = "baseline", point = null) =>
  resolveCommand(r, "default", strategy, hw, [], strategies, taxonomy,
    [], nodes, null, {}, null, null, undefined, null, "http", null, preset, point);
const flag = (argv, name) => argv.includes(name) ? argv[argv.indexOf(name) + 1] : undefined;

test("uniform placement distributes full replicas or splits each replica across whole hosts", () => {
  assert.deepEqual(resolveInstanceTopology({ dp: 4, pp: 2, pcp: 2, tp: 1, nodes: 2, devicesPerNode: 8 }), {
    dp: 4, pp: 2, pcp: 2, tp: 1, dpLocal: 2, nodesPerReplica: 1, devicesPerReplica: 4, devicesPerNodeUsed: 8,
  });
  const spanning = resolveInstanceTopology({ dp: 2, pp: 2, pcp: 2, tp: 2, nodes: 4, devicesPerNode: 8 });
  assert.deepEqual([spanning.nodesPerReplica, spanning.dpLocal, spanning.devicesPerNodeUsed], [2, 1, 4]);
  assert.throws(() => resolveInstanceTopology({ dp: 3, pp: 2, nodes: 2, devicesPerNode: 8 }), /fit evenly/);
  assert.throws(() => resolveInstanceTopology({ dp: 1, pp: 3, nodes: 2, devicesPerNode: 8 }), /fit evenly/);
  assert.throws(() => resolveInstanceTopology({ dp: 2, pp: 2, tp: 8, nodes: 1, devicesPerNode: 8 }), /capacity/);
});

const standalone = (strategy, nodes, axes, hardware = "h100") => run({
  ...recipe, presets: { layout: { label: "Instance", hardware, strategy, ...axes } },
}, hardware, strategy, nodes, "layout");

test("standalone TP omits default PP and PCP flags while validating raw overrides", () => {
  const launch = (overrides) => standalone("single_node_tp", 1, { dp: 1, tp: 4, ...overrides });
  const { argv, instanceTopology } = launch({});
  assert.equal(flag(argv, "--tensor-parallel-size"), "4");
  assert.equal(flag(argv, "--data-parallel-size"), "1");
  assert.equal(flag(argv, "--data-parallel-size-local"), "1");
  assert.ok(!argv.includes("--pipeline-parallel-size"));
  assert.ok(!argv.includes("--prefill-context-parallel-size"));
  assert.deepEqual([instanceTopology.pp, instanceTopology.pcp], [1, 1]);
  assert.throws(() => launch({ args: ["--pipeline_parallel_size=2"] }), /Instance topology: --pipeline-parallel-size/);
  assert.throws(() => launch({ args: ["-pcp=2"] }), /Instance topology: --prefill-context-parallel-size/);
  assert.throws(() => launch({ pcp: 2, remove_args: ["--prefill-context-parallel-size"] }),
    /Instance topology: --prefill-context-parallel-size/);
  assert.equal(flag(launch({ args: ["-pp=1"] }).argv, "--pipeline-parallel-size"), "1");
});

test("multi-node DP + PCP internal LB serves the first node and starts local DP ranks on followers", () => {
  // GLM-5 on two 16-NPU A3 hosts, with four local PCP4 replicas per host.
  const r = standalone("multi_node_dep", 2, { dp: 8, tp: 1, pcp: 4 }, "ascend_910c");
  for (const [i, argv] of [r.headArgv, ...r.workerArgvs].entries()) {
    assert.equal(flag(argv, "--prefill-context-parallel-size"), "4");
    assert.equal(flag(argv, "--data-parallel-size"), "8");
    assert.equal(flag(argv, "--data-parallel-size-local"), "4");
    assert.equal(flag(argv, "--data-parallel-start-rank"), i === 0 ? undefined : "4");
    assert.equal(flag(argv, "--data-parallel-address"), "$HEAD_IP");
    assert.equal(argv.includes("--nnodes"), false);
    assert.equal(argv.includes("--data-parallel-hybrid-lb"), false);
    assert.equal(argv.includes("--headless"), i > 0);
    assert.ok(argv.includes("--enable-expert-parallel"));
  }
  assert.equal(r.instanceTopology.devicesPerNodeUsed, 16);
});

test("four-axis internal DP spans multiple MP replicas with one world-group rendezvous", () => {
  const r = standalone("multi_node_tp_pp", 4, { dp: 2, pp: 2, pcp: 2, tp: 2 });
  for (const [i, argv] of [r.headArgv, ...r.workerArgvs].entries()) {
    for (const name of ["--data-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size", "--tensor-parallel-size"]) {
      assert.equal(flag(argv, name), "2");
    }
    assert.equal(flag(argv, "--nnodes"), "4");
    assert.equal(flag(argv, "--node-rank"), String(i));
    assert.equal(flag(argv, "--master-addr"), "$HEAD_IP");
    assert.equal(flag(argv, "--data-parallel-address"), "$HEAD_IP");
    assert.equal(argv.includes("--headless"), i > 0);
  }
  assert.equal(r.instanceTopology.nodesPerReplica, 2);
  assert.equal(r.instanceTopology.devicesPerNodeUsed, 4);
});

test("structured multi-node Docker preserves the launch arguments and uses host networking", () => {
  for (const hardware of ["h100", "mi300x"]) {
    const strategy = "multi_node_tp";
    const r = { ...recipe, presets: { layout: { label: "Instance", hardware, strategy,
      dp: 2, pp: 2, pcp: 2, tp: 2, args: ["--port", "8130"] } } };
    const render = (preset) => renderCommand(r, "default", strategy, hardware, 4, [], strategies, taxonomy,
      null, null, preset, undefined, true);
    const result = render("layout");
    const argvs = [result.head_argv, ...result.worker_argvs];
    const dockerArgvs = [result.head_docker_argv, ...result.worker_docker_argvs];
    const dockerCommands = [result.head_docker_command, ...result.worker_docker_commands];
    for (const [i, argv] of argvs.entries()) {
      const dockerArgv = dockerArgvs[i];
      assert.equal(flag(dockerArgv, "--network"), "host");
      assert.ok(!dockerArgv.includes("-p"));
      assert.deepEqual(dockerArgv.slice(2 - argv.length), argv.slice(2));
      assert.match(dockerCommands[i], /--network host/);
      assert.match(dockerCommands[i], /--port 8130\b/);
      assert.doesNotMatch(dockerCommands[i], / -p \d/);
    }
    assert.equal(flag(render("baseline").head_docker_argv, "-p"), "8000:8000");
  }
});

test("standalone four-axis layouts reject contradictory late overrides and incompatible DCP", () => {
  const runAxes = (args) => standalone("single_node_tep", 1, { dp: 2, tp: 2, pp: 2, args });
  assert.throws(() => runAxes(["--pipeline_parallel_size=1"]), /Instance topology: --pipeline-parallel-size/);
  assert.throws(() => runAxes(["-dpe"]), /Instance topology: --data-parallel-external-lb/);
  assert.throws(() => runAxes(["-dcp=3"]), /DCP 3 is incompatible/);
  assert.throws(() => standalone("single_node_tp", 1, {
    dp: 2, tp: 2, pcp: 2, args: ["-dcp=2", "--dcp_comm_backend=a2a"],
  }), /requires the ag_rs communication backend/);
  assert.throws(() => runAxes(["--distributed-executor-backend=uni"]), /requires multiprocessing/);
  const r = runAxes(["-dcp=2", "-tp=2"]);
  assert.equal(r.argv.filter((arg) => arg === "--tensor-parallel-size").length, 1);
  assert.equal(flag(r.argv, "--decode-context-parallel-size"), "2");
  assert.equal(r.instanceTopology.dp, 2);
});

test("standalone DP validates the selected DCP on the head and workers", () => {
  const strategy = "multi_node_tp";
  const hardware = "h200";
  const r = {
    ...recipe,
    model: { ...recipe.model, base_args: ["-dcp=8", "--dcp_comm_backend=a2a"] },
    decode_context_parallel: { sizes: [2, 4, 8] },
    presets: { layout: { label: "DP", hardware, strategy, dp: 4, tp: 2, select: { nodes: 2, dcp: 2 } } },
  };
  const render = (strict, opts) => renderCommand(r, "default", strategy, hardware, 2, [], strategies, taxonomy,
    null, null, "layout", undefined, strict, opts);
  const selected = render(true);
  for (const argv of [selected.head_argv, ...selected.worker_argvs]) {
    assert.equal(flag(argv, "--decode-context-parallel-size"), "2");
    assert.equal(flag(argv, "--dcp-comm-backend"), "a2a");
  }
  const off = render(false, { linked: new Set(["dcp"]), dcp: 1 });
  for (const argv of [off.head_argv, ...off.worker_argvs]) {
    assert.ok(!argv.includes("--decode-context-parallel-size"));
    assert.ok(!argv.includes("--dcp-comm-backend"));
  }
});

test("standalone presets retain the host's ordered devices and check concrete visibility constraints", () => {
  const runMask = (mask) => standalone("single_node_tp", 1, {
    dp: 2, tp: 1, pcp: 2, env: { CUDA_VISIBLE_DEVICES: mask },
  });
  const r = runMask("5,1,7,3");
  assert.equal(r.env.CUDA_VISIBLE_DEVICES, "5,1,7,3");
  assert.equal(r.instanceTopology.devicesPerNodeUsed, 4);
  assert.throws(() => runMask("0,1,2"), /Instance topology: CUDA_VISIBLE_DEVICES/);
  assert.throws(() => runMask("0,0,1,2,3"), /Instance topology: CUDA_VISIBLE_DEVICES/);
  assert.equal(runMask("$CUDA_VISIBLE_DEVICES").env.CUDA_VISIBLE_DEVICES, "$CUDA_VISIBLE_DEVICES");
});

test("structured device IDs index the ordered visibility mask and cover every local DP rank", () => {
  const runIds = (args) => standalone("single_node_tp", 1, {
    dp: 2, tp: 2, args, env: { CUDA_VISIBLE_DEVICES: "6,2,1,7,4" },
  });
  const r = runIds(["--device_ids=3,1,0,2"]);
  assert.equal(flag(r.argv, "--device-ids"), "3,1,0,2");
  assert.equal(flag(runIds(["--device-ids=3,1,0,2,4"]).argv, "--device-ids"), "3,1,0,2,4");
  assert.throws(() => runIds(["--device-ids=0"]), /--device-ids must supply at least 4 distinct/);
  assert.throws(() => runIds(["--device-ids", "0,1,2,2"]), /--device-ids must supply at least 4 distinct/);
  assert.throws(() => runIds(["--device-ids", "0,1,2,5"]), /from CUDA_VISIBLE_DEVICES/);
});

test("multi-host MP replicas in one DP service require a shared rank group", () => {
  const strategy = "multi_node_tp_pp";
  const p = { label: "Dense DP", hardware: "h100", strategy, dp: 2, pp: 2, tp: 4 };
  const dense = { ...recipe, model: { ...recipe.model, architecture: "dense" }, presets: { p } };
  assert.throws(() => run(dense, "h100", strategy, 4, "p"), /dense DP replica spanning hosts/);
  assert.equal(run(dense, "h100", strategy, 2, "p").instanceTopology.dpLocal, 1);
});

test("native PCP uses the chosen hardware map and reserves devices before automatic TP", () => {
  const r = { ...recipe, strategy_overrides: { single_node_tp: { pcp: { h100: 4, "arch:gfx942": 2 } } } };
  for (const [hw, tp, pcp] of [["h100", 2, 4], ["mi300x", 1, 2]]) {
    const result = run(r, hw);
    assert.equal(result.pcp, pcp);
    assert.equal(result.tp, tp);
    assert.equal(flag(result.argv, "--prefill-context-parallel-size"), String(pcp));
    assert.equal(flag(result.argv, "--tensor-parallel-size"), String(tp));
    assert.deepEqual(result.argv.slice(0, 3), ["vllm", "serve", "example/pcp"]);
    assert.equal(result.env.ASCEND_RT_VISIBLE_DEVICES, undefined);
  }
  const unmatched = run(r, "h200");
  assert.equal(unmatched.pcp, undefined);
  assert.equal(flag(unmatched.argv, "--prefill-context-parallel-size"), undefined);
});

test("native preset points can change or disable PCP without changing the baseline", () => {
  const on = run(recipe, "h100", "single_node_tp", 1, "h100", "two");
  assert.deepEqual([on.tp, on.pcp], [2, 2]);
  const off = run(recipe, "h100", "single_node_tp", 1, "h100", "one");
  assert.deepEqual(off.argv, run(recipe, "h100").argv);
  assert.equal(off.pcp, undefined);
});

test("upstream CUDA and ROCm GSM8K layouts use ordinary vllm serve", () => {
  // vLLM v0.32.0 tests/evals/gsm8k/configs/{GLM-5.2-NVFP4-TP1-PCP4-EP,
  // DeepSeek-V2-Lite-Instruct-FP8-TP1-PCP2-ROCm}.yaml.
  for (const [hardware, model, pcp, moeBackend] of [
    ["b200", "nvidia/GLM-5.2-NVFP4", 4, "flashinfer_cutlass"],
    ["mi355x", "RedHatAI/DeepSeek-Coder-V2-Lite-Instruct-FP8", 2, "triton"],
  ]) {
    const r = { ...recipe, model: { model_id: model }, presets: {
      eval: { label: "GSM8K", hardware, strategy: "single_node_tp", tp: 1, pcp,
        args: ["--enable-expert-parallel", "--moe-backend", moeBackend], env: { VLLM_USE_V2_MODEL_RUNNER: "1" } },
    } };
    const result = run(r, hardware, "single_node_tp", 1, "eval");
    assert.deepEqual(result.argv, ["vllm", "serve", model, "--tensor-parallel-size", "1",
      "--prefill-context-parallel-size", String(pcp), "--enable-expert-parallel", "--moe-backend", moeBackend]);
    assert.equal(result.env.VLLM_USE_V2_MODEL_RUNNER, "1");
  }
});

test("native multi-node PCP spans nodes and keeps the head and each follower consistent", () => {
  const r = run(recipe, "gb300", "multi_node_tp", 2, "gb300");
  assert.throws(() => run(recipe, "gb300", "multi_node_tp", 1, "gb300"), {
    name: "RangeError", message: /^PCP .*at least two nodes/,
  });
  assert.deepEqual([r.tp, r.pcp], [1, 8]);
  for (const [rank, argv] of [r.headArgv, ...r.workerArgvs].entries()) {
    assert.equal(flag(argv, "--tensor-parallel-size"), "1");
    assert.equal(flag(argv, "--prefill-context-parallel-size"), "8");
    assert.equal(flag(argv, "--decode-context-parallel-size"), "8");
    assert.equal(flag(argv, "--nnodes"), "2");
    assert.equal(flag(argv, "--node-rank"), String(rank));
    assert.equal(argv.includes("--headless"), rank > 0);
  }
  const raw = structuredClone(recipe);
  delete raw.presets.gb300.tp;
  delete raw.presets.gb300.pcp;
  raw.presets.gb300.args.unshift("--tensor-parallel-size", "1", "--prefill-context-parallel-size", "8");
  const legacy = run(raw, "gb300", "multi_node_tp", 2, "gb300");
  for (const axis of ["--tensor-parallel-size", "--prefill-context-parallel-size", "--decode-context-parallel-size", "--nnodes", "--node-rank"]) {
    assert.equal(flag(r.headArgv, axis), flag(legacy.headArgv, axis));
    assert.equal(flag(r.workerArgv, axis), flag(legacy.workerArgv, axis));
  }
});

test("reject oversubscription, uneven multi-node ranks, and conflicting late CLI spellings", () => {
  const runGb = (extra, nodes = 2) => run({ ...recipe, presets: {
    gb300: { ...recipe.presets.gb300, args: [], ...extra },
  } }, "gb300", "multi_node_tp", nodes, "gb300");
  assert.throws(() => runGb({ tp: 2, pcp: 8 }), /PCP layout/);
  assert.throws(() => runGb({ tp: 16, pcp: undefined }), /fit evenly/);
  assert.throws(() => runGb({ tp: 1, pcp: 3 }), /fit evenly/);
  assert.throws(() => runGb({ args: ["-tp=2"] }), /conflicts with the declared tp/);
  assert.throws(() => runGb({ args: ["--prefill_context_parallel_size=4"] }), /matching the declared pcp/);
  assert.throws(() => runGb({ args: ["-dcp=4"] }), /PCP launch requires DCP/);
  assert.throws(() => runGb({ args: ["-dcp=8", "--dcp_comm_backend=a2a"] }), /ag_rs/);
  assert.throws(() => runGb({ args: ["--nnodes", "4"] }), /PCP layout/);
  assert.throws(() => runGb({ args: ["-n=4"] }), /PCP layout/);
  assert.throws(() => runGb({ args: ["-r", "3"] }), /PCP layout/);
  const r = runGb({ args: ["-pcp=8", "--tensor_parallel_size", "1"] });
  assert.equal(r.headArgv.filter((arg) => arg === "--prefill-context-parallel-size").length, 1);
});

test("native PCP preset and overlay declarations preserve hardware and strategy scope", () => {
  const schema = buildRecipeSchema({ taxonomy, strategies });
  const validate = new Ajv({ strict: false }).compile(schema.properties.strategy_overrides);
  assert.ok(validate({ single_node_tp: { pcp: 4 }, multi_node_tp: { pcp: { gb300: 8 } } }));
  assert.equal(validate({ multi_node_tp: { pcp: 0 } }), false);
  assert.equal(validate({ single_node_dep: { pcp: 4 } }), false);
  assert.deepEqual(validatePresets(recipe, taxonomy, recipe.compatible_strategies), []);
  const misplaced = { ...recipe, presets: { p: { label: "PCP", hardware: "h100", strategy: "pd_cluster", pcp: 4 } } };
  assert.ok(validatePresets(misplaced, taxonomy, ["pd_cluster"]).some((e) => e.includes(".pcp:")));
  const ctx = resolveScope({ brands: ["Huawei"] }, taxonomy);
  const ov = { strategy_overrides: { single_node_tp: { pcp: { ascend_910b: 4 } } } };
  assert.deepEqual(applyOverlay(recipe, ov, { ctx, source: "vllm-ascend" }).recipe.strategy_overrides, ov.strategy_overrides);
  assert.ok(applyOverlay(recipe, { strategy_overrides: { single_node_tp: { pcp: { h100: 4 } } } }, { ctx, source: "vllm-ascend" }).errors.length);
});
