import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { renderAscendPoolLaunch, validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { poolLaunchGroups } from "../src/lib/pool-stage-view.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

function layout(memcache = false) {
  const worker = (id, device, rank, role) => ({
    id, host: "server", devices: [device], dp_start: rank, local_dp: 1,
    http_port: 8000 + device, kv_port: 16000 + device, lookup_id: role,
  });
  return {
    strategy: "pd_cluster", router_port: 9000,
    select: { pd_router: "ascend", pd_connector: "mooncake_ascend",
      kv_offload: memcache ? "ascend_store_memcache" : "ascend_store_mooncake" },
    roles: {
      prefill: { parallelism: "tp", tp: 1, processes: [worker("p", 0, 0, "prefill")] },
      decode: { parallelism: "dep", tp: 1, rank_arg: "rank",
        processes: [worker("d0", 1, 0, "decode"), worker("d1", 2, 1, "decode")] },
    },
    pd_launch: { hosts: ["server"], proxy: { host: "server" },
      stages: [{ start: ["d0","d1"] }, { wait: { http_ready: ["d0", "d1"] } },
        { start: ["p"], wait: "http_ready" }, { start: ["proxy"] }] },
  };
}

function render(preset, poolInputs) {
  validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 });
  return renderAscendPoolLaunch({ preset, poolInputs, selectedConnector: "mooncake_ascend",
    proxy: { script: "proxy.py", display_name: "Proxy" },
    build(role) {
      const transfer = { kv_connector: "MooncakeConnectorV2", kv_role: role === "prefill" ? "kv_producer" : "kv_consumer" };
      const env = preset.select.kv_offload === "ascend_store_memcache"
        ? { MMC_LOCAL_CONFIG_PATH: "$MEMCACHE_CONFIG_DIR/" + role + ".ini" }
        : { MOONCAKE_CONFIG_PATH: "$MOONCAKE_CONFIG_PATH" };
      return { env, argv: ["vllm", "serve", "$CHECKPOINT", "--kv-transfer-config", JSON.stringify(transfer)] };
    },
  });
}

test("fixed scalar and per-role JSON args override enabled feature defaults", () => {
  const recipe = ascendPdRecipe(), p = layout();
  recipe.presets = { example: { ...p, hardware: "ascend_950dt", variants: ["default"] } };
  p.pd_launch.model_path = "/mnt/local weights";
  p.pd_launch.unset_env = ["VLLM_PP_LAYER_PARTITION"];
  recipe.variants.default.extra_env = { VLLM_PP_LAYER_PARTITION: "stale" };
  p.roles.prefill.env = { VLLM_PP_LAYER_PARTITION: "15,15" };
  recipe.features.tool_calling = { args: ["--tool-call-parser", "qwen3_xml"] };
  recipe.presets.example.args = ["--tool-call-parser", "qwen3_coder", "--served-model-name", "qualified-model"];
  recipe.presets.example.env = { MOONCAKE_CONFIG_PATH: "${MOONCAKE_CONFIG_PATH}" };
  p.roles.decode.args = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'];
  const run = () => resolveCommand(recipe, "default", "pd_cluster", "ascend_950dt",
    ["tool_calling", "spec_decoding"], loadStrategies(), loadTaxonomy(), [], 1, null, {},
    p.select.kv_offload, null, "python", "ascend", "http", null, "example", null, "mooncake_ascend");
  const result = run();
  for (const role of ["prefill", "decode"]) for (const inst of result[role].processes) {
    const argv = inst.serve_argv;
    assert.deepEqual(argv.slice(0, 3), ["vllm", "serve", "/mnt/local weights"]);
    assert.equal(argv[argv.indexOf("--served-model-name") + 1], "qualified-model");
    assert.equal(argv[argv.indexOf("--tool-call-parser") + 1], "qwen3_coder");
    assert.match(inst.command, /^unset .*VLLM_PP_LAYER_PARTITION/m);
    assert.equal(inst.env.VLLM_PP_LAYER_PARTITION, role === "prefill" ? "15,15" : undefined);
    const spec = JSON.parse(argv[argv.indexOf("--speculative-config") + 1]);
    assert.equal(spec.num_speculative_tokens, role === "decode" ? 3 : 2);
  }
  p.roles.decode.args.push('--kv_transfer_config={"kv_connector":"MultiConnector","kv_role":"kv_consumer"}');
  assert.throws(run, /transfer.*connector|kv-transfer-config/i);
});

test("port and rank collisions report the role and field", () => {
  const preset = layout();
  preset.pd_launch.unset_env = ["MOONCAKE_CONFIG_PATH"];
  assert.throws(() => render(preset), /unset_env.*MOONCAKE_CONFIG_PATH/);
  delete preset.pd_launch.unset_env;
  preset.roles.decode.args = ["-dpp", "8001"];
  assert.throws(() => render(preset), /decode.*rpc-port/);
  preset.roles.decode.args = ["--data-parallel-rpc-port=30001"];
  preset.roles.prefill.args = ["--data_parallel_rpc_port", "30001"];
  assert.doesNotThrow(() => render(preset)); // DP1 uses IPC even with an explicit RPC port
  preset.roles.decode.args = ["--data-parallel-rpc-port", String(preset.router_port)];
  assert.throws(() => render(preset), /rpc-port/);
  delete preset.roles.decode.args;
  preset.roles.decode.processes[1].dp_start = 4;
  assert.throws(() => render(preset), /decode.*DP rank/);
});

test("a prepared pool can render every service without declaring startup stages", () => {
  const preset = layout();
  delete preset.pd_launch.stages;
  const { pdLaunch, prefill, decode, router } = render(preset);
  const groups = poolLaunchGroups(pdLaunch, prefill, decode, router);
  assert.deepEqual(groups.map((group) => group.processes.map((p) => p.id)), [["p", "d0", "d1"], ["proxy"]]);
  assert.ok(groups.every((group) => !group.hint));
});

const linux = { skip: process.platform !== "linux" && "worker processes run on Linux", timeout: 15_000 };
const fakeWorker = `#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

directory = Path(os.environ["TEST_OUTPUT"])
device = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
mode = os.environ.get("TEST_MODE")
if mode is None:
    (directory / device).write_text(json.dumps(sys.argv[1:]))
    sys.exit(0)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
def stop(signum, _):
    (directory / ("signal-" + device)).write_text(str(signum))
    child.wait(timeout=3)
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
(directory / device).write_text(json.dumps([os.getpid(), child.pid, sys.argv[1:]]))
if mode == "fail" and device == "2":
    while not (directory / "1").exists():
        time.sleep(0.01)
    sys.exit(23)
while True:
    time.sleep(0.05)
`;

function setup(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "recipe's $pool "));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(path.join(dir, "vllm"), fakeWorker, { mode: 0o755 });
  const env = { ...process.env, PATH: dir + path.delimiter + process.env.PATH, TEST_OUTPUT: dir };
  const inputs = { "hosts.server.address": "127.0.0.1", "hosts.server.CHECKPOINT": "weights 'local' $HOME",
    "hosts.server.MEMCACHE_CONFIG_DIR": dir, "hosts.server.MOONCAKE_CONFIG_PATH": path.join(dir, "pool.json") };
  fs.writeFileSync(inputs["hosts.server.MOONCAKE_CONFIG_PATH"], "{}");
  return { dir, inputs, env };
}

test("each Memcache worker checks every colocated config before invoking the model", linux, (t) => {
  const { dir, inputs, env } = setup(t);
  const result = render(layout(true), inputs);
  const good = "ubsio.standalone.force_new_disk = false\n";
  const bad = good.replace("false", "true");
  const p = path.join(dir, "prefill.ini"), d = path.join(dir, "decode.ini");
  fs.writeFileSync(p, good);
  fs.writeFileSync(d, bad);
  const worker = result.prefill.processes[0];
  assert.match(worker.preflight_command, /ubsio\.standalone\.force_new_disk/);
  assert.match(worker.launch_command, /^exec vllm serve /);
  assert.doesNotMatch(worker.launch_command, /python3|force_new_disk/);
  assert.equal(worker.command, worker.preflight_command + "\n" + worker.launch_command);
  assert.deepEqual(worker.argv, ["bash", "-c", worker.command]);
  const run = (argv) => spawnSync(argv[0], argv.slice(1), { env, encoding: "utf8" });
  for (const argv of [worker.argv, result.prefill.argv, result.decode.processes[0].argv, result.decode.argv]) {
    const attempt = run(argv);
    assert.notEqual(attempt.status, 0);
    assert.match(attempt.stderr, /decode\.ini/);
    assert.equal(fs.existsSync(path.join(dir, "0")), false);
    assert.equal(fs.existsSync(path.join(dir, "1")), false);
  }
  assert.equal(fs.readFileSync(d, "utf8"), bad);
  fs.writeFileSync(d, good);
  const done = run(worker.argv);
  assert.equal(done.status, 0, done.stderr);
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(dir, "0"))), worker.serve_argv.slice(1));
  assert.equal(worker.serve_argv[2], inputs["hosts.server.CHECKPOINT"]);
  assert.equal(worker.env.MMC_LOCAL_CONFIG_PATH, p);
});

async function waitFor(tested) {
  const until = Date.now() + 4000;
  while (!tested()) {
    assert.ok(Date.now() < until, "worker did not reach expected state");
    await delay(25);
  }
}

for (const mode of ["fail", "signal"]) test("multi-worker node handles " + mode + " and cleans process groups", linux, async (t) => {
  const { dir, inputs, env } = setup(t);
  const { decode } = render(layout(), inputs);
  assert.equal(decode.nodes, 1);
  assert.equal(decode.processes.length, 2);
  const [program, ...args] = decode.argv;
  const runner = spawn(program, args, { env: { ...env, TEST_MODE: mode }, stdio: "ignore" });
  t.after(() => { if (runner.exitCode == null) runner.kill("SIGTERM"); });
  const exited = once(runner, "exit");
  const files = ["1", "2"].map((device) => path.join(dir, device));
  await waitFor(() => files.every((f) => fs.existsSync(f) && fs.statSync(f).size));
  const states = files.map((f) => JSON.parse(fs.readFileSync(f)));
  if (mode === "signal") runner.kill("SIGINT");
  const [code, signal] = await exited;
  assert.equal(signal, null);
  assert.equal(code, mode === "signal" ? 130 : 23);
  if (mode === "signal") for (const device of ["1", "2"]) assert.equal(fs.readFileSync(path.join(dir, "signal-" + device), "utf8"), "2");
  for (const [index, [workerPid, childPid, argv]] of states.entries()) {
    assert.deepEqual(argv, decode.processes[index].serve_argv.slice(1));
    for (const pid of [workerPid, childPid]) {
      const status = "/proc/" + pid + "/stat";
      await waitFor(() => !fs.existsSync(status) || /^.*\) Z /.test(fs.readFileSync(status, "utf8")));
    }
  }
});

test("model_path placeholders resolve from the selected checkpoint", () => {
  const preset = layout();
  preset.pd_launch.model_path = "${MODEL_ROOT}/{model_name}";
  validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 });
  const result = renderAscendPoolLaunch({ preset, modelId: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    selectedConnector: "mooncake_ascend", proxy: { script: "proxy.py", display_name: "Proxy" },
    build(role) {
      const transfer = { kv_connector: "MooncakeConnectorV2", kv_role: role === "prefill" ? "kv_producer" : "kv_consumer" };
      return { env: { MOONCAKE_CONFIG_PATH: "$MOONCAKE_CONFIG_PATH" }, argv: ["vllm", "serve", "id", "--kv-transfer-config", JSON.stringify(transfer)] };
    },
  });
  assert.equal(result.pdLaunch.model_path, "${MODEL_ROOT}/DeepSeek-V4.1-Flash-1214");
  assert.equal(result.prefill.processes[0].serve_argv[2], "${MODEL_ROOT}/DeepSeek-V4.1-Flash-1214");
  assert.match(result.prefill.processes[0].command, /vllm serve "\$\{MODEL_ROOT\}"\/DeepSeek-V4\.1-Flash-1214/);
  preset.pd_launch.model_path = "${MODEL_ROOT}/{model_id}";
  const byId = renderAscendPoolLaunch({ preset, modelId: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    selectedConnector: "mooncake_ascend", proxy: { script: "proxy.py", display_name: "Proxy" },
    build(role) {
      const transfer = { kv_connector: "MooncakeConnectorV2", kv_role: role === "prefill" ? "kv_producer" : "kv_consumer" };
      return { env: { MOONCAKE_CONFIG_PATH: "$MOONCAKE_CONFIG_PATH" }, argv: ["vllm", "serve", "id", "--kv-transfer-config", JSON.stringify(transfer)] };
    },
  });
  assert.equal(byId.prefill.processes[0].serve_argv[2], "${MODEL_ROOT}/deepseek-ai/DeepSeek-V4.1-Flash-1214");
  preset.pd_launch.model_path = "${MODEL_ROOT}/{variant}";
  assert.throws(() => validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 }), /unknown placeholder \{variant\}/);
  preset.pd_launch.model_path = "${MODEL_ROOT}/{model_name}";
  assert.throws(() => renderAscendPoolLaunch({ preset, selectedConnector: "mooncake_ascend",
    proxy: { script: "proxy.py", display_name: "Proxy" }, build: () => ({ env: { MOONCAKE_CONFIG_PATH: "$MOONCAKE_CONFIG_PATH" }, argv: ["vllm", "serve", "id", "--kv-transfer-config", "{}"] }) }),
    /placeholders require a model id/);
});
