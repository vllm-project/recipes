import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { buildDockerArgv, buildDockerRun, resolveCommand } from "../src/lib/command-synthesis.js";
import { envToExports } from "../src/lib/env-format.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { loadStrategies } from "../src/lib/strategies.js";

test("self-references pass through in Docker shell and argv forms", () => {
  const env = { NCCL_IB_HCA: "$NCCL_IB_HCA", NCCL_SOCKET_IFNAME: "$IFACE_NAME", FIXED: "1" };
  const meta = { image: "example/image:tag", gpuFlags: "--gpus all" };
  const shell = buildDockerRun({ command: "vllm serve org/model", env, ...meta });
  const argv = buildDockerArgv({ argv: ["vllm", "serve", "org/model"], env, meta });
  assert.match(shell, /-e NCCL_IB_HCA(?:\s|\\)/);
  assert.doesNotMatch(shell, /NCCL_IB_HCA=/);
  assert.match(shell, /-e NCCL_SOCKET_IFNAME=\$IFACE_NAME/);
  assert.deepEqual(argv.slice(argv.indexOf("NCCL_IB_HCA") - 1, argv.indexOf("NCCL_IB_HCA") + 1), ["-e", "NCCL_IB_HCA"]);
  assert.ok(argv.includes("NCCL_SOCKET_IFNAME=$IFACE_NAME"));
});

test("bare commands preserve unset, set and empty host variables", () => {
  const prelude = envToExports({ NCCL_IB_HCA: "${NCCL_IB_HCA}" });
  const script = `${prelude}\nsh -c 'if [ "\${NCCL_IB_HCA+x}" = x ]; then printf "set:%s" "$NCCL_IB_HCA"; else printf unset; fi'`;
  for (const [setup, expected] of [["", "unset"], ["NCCL_IB_HCA=fic2,vsolar\n", "set:fic2,vsolar"], ["NCCL_IB_HCA=''\n", "set:"]]) {
    const result = spawnSync("sh", ["-eu", "-c", setup + script], { encoding: "utf8", env: { PATH: process.env.PATH } });
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout, expected);
  }
});

test("Kimi's Ascend config and other JSON env values survive shell and Docker rendering", () => {
  const env = {
    ASCEND_LOCAL_COMM_RES: '{"version":"1.3"}',
    EXTRA_CONFIG: `[{"labels":["O'Brien", "$HOME", "two words"], "host":"$ROUTER_HOST"}]`,
  };
  const routerHost = "192.0.2.10";
  const expandedConfig = env.EXTRA_CONFIG.replace("$ROUTER_HOST", routerHost);
  function runShell(script) {
    const result = spawnSync("sh", ["-eu", "-c", script], {
      encoding: "utf8", env: { ...process.env, ROUTER_HOST: routerHost },
    });
    assert.equal(result.status, 0, result.stderr);
    return result.stdout.split("\0").slice(0, -1);
  }

  const exports = envToExports(env);
  const readEnv = `sh -c 'printf "%s\\0" "$ASCEND_LOCAL_COMM_RES" "$EXTRA_CONFIG"'`;
  assert.deepEqual(runShell(`${exports}\n${readEnv}`), [env.ASCEND_LOCAL_COMM_RES, expandedConfig]);

  const meta = { image: "example/image:tag" };
  const serve = ["vllm", "serve", "org/model"];
  const command = buildDockerRun({ command: serve.join(" "), env, ...meta });
  const shellArgs = runShell(`docker() { printf "%s\\0" "$@"; }\n${command}`);
  const argv = buildDockerArgv({ argv: serve, env, meta });
  const expected = (config) => [
    "-e", `ASCEND_LOCAL_COMM_RES=${env.ASCEND_LOCAL_COMM_RES}`,
    "-e", `EXTRA_CONFIG=${config}`, meta.image, "org/model",
  ];
  assert.deepEqual(shellArgs.slice(shellArgs.indexOf("-e")), expected(expandedConfig));
  assert.deepEqual(argv.slice(argv.indexOf("-e")), expected(env.EXTRA_CONFIG));
});

test("810E multi-node roles pass through HCA without overriding explicit values", () => {
  const recipe = {
    model: { model_id: "org/model" },
    variants: { default: { precision: "bf16" } },
  };
  const taxonomy = loadTaxonomy();
  const strategies = loadStrategies();
  const get = (hw, strategy, nodes, pdNodes = null, configured = undefined) => {
    const model = configured ? { ...recipe, model: { ...recipe.model, base_env: { NCCL_IB_HCA: configured } } } : recipe;
    return resolveCommand(model, "default", strategy, hw, [], strategies, taxonomy, [], nodes, pdNodes);
  };
  const multi = get("810e", "multi_node_tep", 2);
  assert.equal(multi.env.NCCL_IB_HCA, "$NCCL_IB_HCA");
  assert.equal(multi.env.PCCL_NET_PLUGIN_ENABLE, "1");
  assert.equal(get("810e", "multi_node_tep", 2, null, "custom").env.NCCL_IB_HCA, "custom");
  assert.equal(get("810e", "multi_node_tep", 1).env.NCCL_IB_HCA, undefined);
  assert.equal(get("810e", "single_node_tp", 1).env.NCCL_IB_HCA, undefined);
  assert.equal(get("810e", "single_node_tp", 1).env.PCCL_NET_PLUGIN_ENABLE, undefined);
  assert.equal(get("m890", "multi_node_tep", 2).env.NCCL_IB_HCA, undefined);
  assert.equal(get("m890", "multi_node_tep", 2).env.PCCL_NET_PLUGIN_ENABLE, undefined);
  const pd = get("810e", "pd_cluster", 3, { prefill: { nodes: 2 }, decode: { nodes: 1 } });
  assert.equal(pd.prefill.env.NCCL_IB_HCA, "$NCCL_IB_HCA");
  assert.equal(pd.prefill.env.PCCL_NET_PLUGIN_ENABLE, "1");
  assert.equal(pd.decode.env.NCCL_IB_HCA, undefined);
  assert.equal(pd.decode.env.PCCL_NET_PLUGIN_ENABLE, undefined);
  const explicit = { ...recipe, model: { ...recipe.model, base_env: { PCCL_NET_PLUGIN_ENABLE: "0" } } };
  assert.equal(resolveCommand(explicit, "default", "multi_node_tep", "810e", [], strategies, taxonomy, [], 2).env.PCCL_NET_PLUGIN_ENABLE, "0");
});

test("PD env follows the selected pool size and legacy topology when omitted", () => {
  const recipe = {
    model: { model_id: "org/model" },
    variants: { default: { precision: "bf16" } },
    strategy_overrides: { pd_cluster: { prefill: { nodes: { "810e": 2 } }, decode: { nodes: 1 } } },
  };
  const resolve = (r, pools) => resolveCommand(r, "default", "pd_cluster", "810e", [],
    loadStrategies(), loadTaxonomy(), [], 1, pools);
  const check = (pool, nodes) => {
    assert.equal(pool.nodes, nodes);
    assert.equal(pool.env.PCCL_NET_PLUGIN_ENABLE, nodes > 1 ? "1" : undefined);
  };
  check(resolve(recipe).prefill, 0);
  check(resolve(recipe).decode, 0);
  assert.equal(resolve(recipe).prefill.tp, 8);
  assert.equal(resolve(recipe).decode.tp, 8);
  const tuned = { ...recipe, presets: { lane: { hardware: "810e", strategy: "pd_cluster",
    default: true, roles: { decode: { nodes: 3 } } } } };
  check(resolve(tuned).decode, 0);
  check(resolve(tuned, { prefill: 2, decode: 3 }).decode, 3);
  const picked = resolve(tuned, { prefill: 1, decode: { nodes: 0 } });
  check(picked.prefill, 1);
  check(picked.decode, 0);
});

test("omitted P/D selection keeps a single eight-GPU node split in half", () => {
  const recipe = {
    model: { model_id: "org/model" },
    variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    strategy_overrides: { pd_cluster: { prefill: { nodes: 2 }, decode: { nodes: 2 } } },
  };
  const result = resolveCommand(recipe, "default", "pd_cluster", "b200", [],
    loadStrategies(), loadTaxonomy(), [], 1, null);
  for (const role of [result.prefill, result.decode]) {
    assert.equal(role.nodes, 0);
    assert.equal(role.tp, 4);
    assert.equal(role.poolGpus, 4);
  }
});
