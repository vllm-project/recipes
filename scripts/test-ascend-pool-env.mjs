import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { test } from "node:test";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { validatePoolPreset } from "../src/lib/recipe-presets.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();
const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
const memcacheLib = "/opt/Memcache's $HOME";
const fabricLib = "/opt/fabric lib";

function poolCommand(preset, expression, poolInputs = {}) {
  const recipe = poolRecipe();
  const plan = recipe.presets[preset];
  plan.env = { ...plan.env, LD_LIBRARY_PATH: expression };
  const query = new URLSearchParams({ preset, hardware: plan.hardware, variant: plan.variants[0],
    strategy: plan.strategy, kv_offload: plan.select.kv_offload });
  const { rendering } = resolveSelection(recipe, query, strategies, taxonomy, {
    poolInputs: { MEMCACHE_LIB_DIR: memcacheLib, MEMFABRIC_LIB_DIR: fabricLib, ...poolInputs },
  });
  const worker = rendering.prefill?.node_commands[0].processes[0] ?? rendering;
  const assignment = worker.command.split("\n").find((line) => line.startsWith("export LD_LIBRARY_PATH="));
  assert.ok(assignment, "missing library path in the generated command");
  return { assignment, inputs: (rendering.pd_launch ?? rendering.single_engine_pool).inputs, value: worker.env.LD_LIBRARY_PATH };
}

function applyAssignment(assignment, python, inherited) {
  const script = ["set -eu", "unset PYTHON_LIB_DIR LD_LIBRARY_PATH",
    python === undefined ? "" : 'export PYTHON_LIB_DIR="$1"',
    inherited === undefined ? "" : 'export LD_LIBRARY_PATH="$2"',
    assignment, 'printf %s "$LD_LIBRARY_PATH"'].join("\n");
  const run = spawnSync(bash, ["-c", script, "worker", python ?? "", inherited ?? ""], { encoding: "utf8" });
  assert.ifError(run.error);
  assert.equal(run.status, 0, run.stderr);
  return run.stdout;
}

const mooncakeDir = "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake";
const inherited = "/opt/previous library:'$HOME'";
const python = "/opt/python lib";
const configurations = [
  { model: "Qwen3.5-397B", value: mooncakeDir + ":${LD_LIBRARY_PATH:-}",
    expected: (_, lib) => mooncakeDir + ":" + (lib ?? "") },
  { model: "Qwen3.6-35B",
    value: "${MEMCACHE_LIB_DIR}:${MEMFABRIC_LIB_DIR}${PYTHON_LIB_DIR:+:${PYTHON_LIB_DIR}}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}",
    expected: (py, lib) => [memcacheLib, fabricLib, py, lib].filter(Boolean).join(":") },
  { model: "DeepSeek-V4-Flash", value: "${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/",
    expected: (_, lib) => (lib ? lib + ":" : "") + "/usr/local/lib/" },
];

// These expressions occur in the v0.34 launchers and the Qwen3.6 Memcache environment they source.
// https://github.com/vllm-project/vllm-ascend/tree/5da459848f8859c3bcd707c4e6d464ddc20ef1db/docs/source/tutorials/models
for (const config of configurations) test(config.model + " pool library path under Bash set -u", () => {
  for (const key of ["pd", "memcache"]) {
    const { assignment, inputs } = poolCommand(key, config.value);
    assert.ok(!inputs.some((input) => ["LD_LIBRARY_PATH", "PYTHON_LIB_DIR"].includes(input.variable)));
    for (const [py, lib] of [[undefined, undefined], ["", ""], [python, undefined], [undefined, inherited], [python, inherited]]) {
      assert.equal(applyAssignment(assignment, py, lib), config.expected(py, lib));
    }
  }

  const bound = poolCommand("pd", config.value, { LD_LIBRARY_PATH: inherited, PYTHON_LIB_DIR: python });
  assert.equal(bound.value, config.expected(python, inherited));
  assert.equal(applyAssignment(bound.assignment), bound.value);
});

test("pool unset_env respects remove_env before exporting explicit process settings", () => {
  const recipe = poolRecipe();
  const plan = recipe.presets.pd;
  plan.env = { HCCL_CONNECT_TIMEOUT: "600", HCCL_BUFFSIZE: "256" };
  plan.remove_env = ["HCCL_BUFFSIZE"];
  plan.roles.prefill.remove_env = ["HCCL_CONNECT_TIMEOUT"];
  plan.pd_launch.unset_env = ["HCCL_CONNECT_TIMEOUT", "HCCL_BUFFSIZE"];
  const query = new URLSearchParams({ preset: "pd", hardware: plan.hardware, strategy: plan.strategy,
    variant: plan.variants[0], kv_offload: plan.select.kv_offload });
  const render = () => resolveSelection(recipe, query, strategies, taxonomy).rendering;
  const { prefill, decode } = render();
  const worker = prefill.node_commands[0].processes[0];
  assert.match(worker.command, /^unset .*HCCL_CONNECT_TIMEOUT/m);
  assert.doesNotMatch(worker.command, /^export (HCCL_CONNECT_TIMEOUT|HCCL_BUFFSIZE)=/m);
  assert.equal(worker.env.HCCL_CONNECT_TIMEOUT, undefined);
  const peer = decode.node_commands[0].processes[0];
  assert.equal(peer.env.HCCL_CONNECT_TIMEOUT, "600");
  assert.equal(peer.env.HCCL_BUFFSIZE, undefined);

  plan.roles.prefill.processes[0].env = { HCCL_CONNECT_TIMEOUT: "900" };
  assert.equal(render().prefill.node_commands[0].processes[0].env.HCCL_CONNECT_TIMEOUT, "900");
});

test("pool validation only requires variables referenced by active process environments", () => {
  const plan = poolRecipe().presets.pd;
  plan.env = { CACHE_DIR: "$CACHE_ROOT/models" };
  plan.pd_launch.unset_env = ["CACHE_ROOT"];
  plan.roles.prefill.remove_env = ["CACHE_DIR"];
  const validate = () => validatePoolPreset(plan, { brand: "Huawei", gpu_count: 8 });
  assert.throws(validate, /unset_env conflicts with required variable CACHE_ROOT/);
  plan.roles.decode.remove_env = ["CACHE_DIR"];
  assert.doesNotThrow(validate);
});

test("pool parameters with other shell operators remain literal", () => {
  const unsupported = "${LD_LIBRARY_PATH:+$(printf unused)}";
  const { assignment } = poolCommand("pd", unsupported);
  assert.equal(applyAssignment(assignment, python, inherited), unsupported);
});
