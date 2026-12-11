import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { test } from "node:test";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { copySelectionMarkdown, selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";
import { poolStageTabs } from "../src/lib/pool-stage-view.js";
import { toBuilderRecipe } from "../src/lib/recipe-utils.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();
const libraryPath = "$MEMCACHE_INSTALL_PATH/memcache_hybrid/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib/";

// DeepSeek-V4.1-Flash §5.3.1–4. Cover the launcher-expanded ranks, pool
// configuration and role flags; storage services are already running.
// https://github.com/vllm-project/vllm-ascend/blob/9eccfbff0ccf74c20db677123dc02bcd797a864b/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#L1767-L3055
const examples = [
  { hardware: "ascend_950dt_8x", backend: "memcache", prefill: 8, decode: 8, pcp: 1 },
  { hardware: "ascend_910c", backend: "memcache", prefill: 4, decode: 16, pcp: 4 },
  { hardware: "ascend_910b", backend: "memcache", prefill: 2, decode: 8, pcp: 4 },
  { hardware: "ascend_950dt_8x", backend: "mooncake", prefill: 8, decode: 8, pcp: 1 },
];

function connector(example, prefill) {
  const a2 = example.hardware === "ascend_910b";
  const a3 = example.hardware === "ascend_910c";
  const kv_role = prefill ? "kv_producer" : "kv_consumer";
  const port = prefill ? 26010 : 27010;
  const kv_port = a2 || a3 ? String(prefill ? 30000 : 30100) : port;
  return {
    kv_connector: "MultiConnector", kv_role,
    ...(a3 && { kv_port, engine_id: prefill ? "0" : "1" }),
    ...(!a2 && !a3 && { kv_load_failure_policy: "fail" }),
    kv_connector_extra_config: { connectors: [
      { kv_connector: "MooncakeConnectorV2", kv_role, kv_port,
        ...(a2 && { kv_connector_extra_config: { pull_transfer_mode: "batch" } }) },
      { kv_connector: "AscendStoreConnector", kv_role, kv_connector_extra_config: {
        backend: example.backend,
        lookup_rpc_port: a2 && !prefill ? "1" : "0",
        use_layerwise: prefill && (a3 || example.backend === "mooncake"),
        ...(a2 && !prefill && { save_decode_cache: true }),
      } },
    ] },
  };
}

function recipeFor(example, multiPort = false) {
  const { hardware, backend } = example;
  const a2 = hardware === "ascend_910b";
  const a3 = hardware === "ascend_910c";
  const recipe = ascendPdRecipe();
  recipe.meta.hardware = { [hardware]: "supported" };
  recipe.variants.default.supported_hardware = [hardware];
  recipe.variants.default.model_id = "deepseek-ai/DeepSeek-V4.1-Flash";
  const preset = recipe.presets.ascend_pd;
  preset.hardware = hardware;
  preset.select.kv_offload = "ascend_store_" + backend;
  preset.router_port = a2 ? 2999 : 1999;
  preset.pd_launch = {
    hosts: ["p", "d"], proxy: { host: "p", ...(a3 && { bind: "$HOST_P" }), ...(!a2 && { args: ["--workers", "4"] }) },
    ...(backend === "memcache" && { memcache_storage: a2 ? "ssd" : "dram" }),
  };
  preset.env = backend === "mooncake" ? { MOONCAKE_CONFIG_PATH: "$HOME/dsv41-pd/mooncake.json" } : {
    MMC_LOCAL_CONFIG_PATH: "$MEMCACHE_CONFIG_DIR/mmc-local.conf",
    ...((a2 || a3) && { LD_LIBRARY_PATH: libraryPath }),
  };
  for (const role of ["prefill", "decode"]) {
    const prefill = role === "prefill";
    const host = prefill ? "p" : "d";
    const pcp = prefill ? example.pcp : 1;
    const prefixCaching = backend === "memcache" && (prefill || (!a2 && !a3));
    preset.roles[role] = {
      tp: 1, pcp, parallelism: "dep", rank_arg: multiPort ? "start_rank" : "rank",
      args: [
        "--data-parallel-address", prefill ? "$HOST_P" : "$HOST_D", "--data-parallel-rpc-port", "12321",
        prefill ? "--swa-bounded-replay" : "--no-swa-bounded-replay",
        prefixCaching ? "--enable-prefix-caching" : "--no-enable-prefix-caching",
        ...(a3 && !prefill ? ["--async-scheduling"] : []),
        "--kv-transfer-config", JSON.stringify(connector(example, prefill)),
      ],
      processes: multiPort ? [{
        id: host + "0", host, local_dp: example[role], dp_start: 0, http_port: 7100,
        http_ports: Array.from({ length: example[role] }, (_, rank) => 7100 + rank),
        devices: Array.from({ length: pcp * example[role] }, (_, device) => device),
      }] : Array.from({ length: example[role] }, (_, rank) => ({
        id: host + rank, host, local_dp: 1, dp_start: rank, http_port: 7100 + rank,
        devices: Array.from({ length: pcp }, (_, device) => rank * pcp + device),
      })),
    };
  }
  const query = new URLSearchParams({ hardware, preset: "ascend_pd", kv_offload: preset.select.kv_offload });
  return { recipe, query };
}

function render(example, poolInputs) {
  const { recipe, query } = recipeFor(example);
  return resolveSelection(recipe, query, strategies, taxonomy, { poolInputs }).rendering;
}

for (const example of examples) {
  test("DeepSeek-V4.1-Flash §5.3 " + example.hardware + " " + example.backend, () => {
    const result = render(example);
    assert.equal(result.pd_launch.backend, "ascend_store_" + example.backend);
    const endpointArgs = [];
    for (const role of ["prefill", "decode"]) {
      const prefill = role === "prefill";
      const count = example[role];
      const ports = Array.from({ length: count }, (_, rank) => String(7100 + rank));
      const name = prefill ? "prefiller" : "decoder";
      endpointArgs.push("--" + name + "-hosts", ...Array(count).fill(prefill ? "$HOST_P" : "$HOST_D"), "--" + name + "-ports", ...ports);
      assert.equal(result[role].node_commands.length, 1);
      const [node] = result[role].node_commands;
      const { processes } = node;
      assert.ok(!Object.hasOwn(node, "instances"));
      assert.equal(processes.length, count);
      assert.equal(result[role].pcp, prefill ? example.pcp : 1);
      for (const [rank, worker] of processes.entries()) {
        const args = worker.serve_argv;
        assert.equal(args.filter((arg) => arg === "--kv-transfer-config").length, 1);
        assert.deepEqual(JSON.parse(args[args.indexOf("--kv-transfer-config") + 1]), connector(example, prefill));
        assert.equal(args[args.indexOf("--port") + 1], ports[rank]);
        assert.equal(args[args.indexOf("--data-parallel-size") + 1], String(count));
        assert.equal(args[args.indexOf("--data-parallel-rank") + 1], String(rank));
        assert.equal(args[args.indexOf("--data-parallel-address") + 1], prefill ? "$HOST_P" : "$HOST_D");
        assert.ok(args.includes(prefill ? "--swa-bounded-replay" : "--no-swa-bounded-replay"));
        assert.equal(args.includes("--async-scheduling"), !prefill && example.hardware === "ascend_910c");
        if (example.backend === "mooncake") assert.ok(args.includes("--no-enable-prefix-caching"));
      }
    }
    const a2 = example.hardware === "ascend_910b";
    assert.deepEqual(result.router.argv.slice(2), [
      "--host", example.hardware === "ascend_910c" ? "$HOST_P" : "0.0.0.0",
      "--port", a2 ? "2999" : "1999", ...endpointArgs, ...(a2 ? [] : ["--workers", "4"]),
    ]);
  });
}

for (const example of examples.filter((entry) => entry.hardware !== "ascend_910b")) {
  test("DeepSeek native multi-port DP preserves the " + example.hardware + " " + example.backend + " rank topology", () => {
    const { recipe, query } = recipeFor(example, true);
    const result = resolveSelection(recipe, query, strategies, taxonomy).rendering;
    const individual = render(example);
    assert.deepEqual(result.router.argv, individual.router.argv);
    for (const role of ["prefill", "decode"]) {
      const [node] = result[role].node_commands;
      assert.equal(result[role].node_commands.length, 1);
      assert.equal(node.processes.length, 1);
      const [worker] = node.processes, argv = worker.serve_argv;
      assert.equal(argv[argv.indexOf("--data-parallel-size") + 1], String(example[role]));
      assert.equal(argv[argv.indexOf("--data-parallel-size-local") + 1], String(example[role]));
      assert.equal(argv[argv.indexOf("--data-parallel-start-rank") + 1], "0");
      assert.ok(argv.includes("--data-parallel-multi-port-external-lb"));
      assert.ok(!argv.includes("--data-parallel-rank"));
      assert.equal(node.command, worker.command);
      assert.deepEqual(JSON.parse(argv[argv.indexOf("--kv-transfer-config") + 1]), connector(example, role === "prefill"));
      // The Ascend supervisor assigns TP × PP × PCP devices and port + local rank.
      const pcp = role === "prefill" ? example.pcp : 1;
      for (const [rank, child] of individual[role].node_commands[0].processes.entries()) {
        assert.equal(worker.http_ports[rank], child.http_port);
        assert.deepEqual(worker.devices.slice(rank * pcp, (rank + 1) * pcp), child.devices);
      }
      assert.equal(worker.env.ASCEND_RT_VISIBLE_DEVICES, worker.devices.join(","));
    }
  });
}

test("multi-port A3 Prefill and Decode share one command per host across the page, Copy and exports", async (t) => {
  const { recipe, query } = recipeFor(examples.find((entry) => entry.hardware === "ascend_910c"), true);
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const options = { strategies, taxonomy, urls: selectionUrls("https://recipes.example", recipe.hf_id, query, "ascend_910c") };
  const markdown = selectionMarkdown(recipe, resolved, options);
  t.mock.method(globalThis, "fetch", async () => Response.json({ guide: recipe.guide }));
  const builderRecipe = toBuilderRecipe(recipe);
  const builder = resolveSelection(builderRecipe, query, strategies, taxonomy);
  assert.equal(await copySelectionMarkdown(builderRecipe, builder, options), markdown);
  const json = await Response.json(resolved.rendering).json();
  const tabs = poolStageTabs(builder.rendering.pd_launch, builder.rendering);
  for (const role of ["prefill", "decode"]) {
    const tab = tabs.find((entry) => entry.role === role);
    assert.equal(tab.nodes.length, 1);
    assert.equal(tab.nodes[0].processes.length, 1);
    const command = tab.nodes[0].processes[0].command;
    assert.equal(json[role].node_commands[0].processes[0].command, command);
    assert.ok(markdown.includes("\n```bash\n" + command + "\n```"));
    assert.equal(markdown.split(command).length - 1, 1);
  }
  assert.equal(tabs.find((entry) => entry.isRouter).command, json.router.command);
  assert.ok(markdown.includes(json.router.command));
});

test("Memcache paths append the inherited library path only when nonempty under set -u", () => {
  const example = examples.find((entry) => entry.hardware === "ascend_910b");
  const install = "/opt/worker's $(printf text) dir";
  const result = render(example, { MEMCACHE_INSTALL_PATH: install });
  assert.ok(!result.pd_launch.inputs.some((input) => input.variable === "LD_LIBRARY_PATH"));
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  for (const role of ["prefill", "decode"]) {
    const command = result[role].node_commands[0].processes[0].command;
    const assignment = command.split("\n").find((line) => line.startsWith("export LD_LIBRARY_PATH="));
    assert.ok(assignment);
    for (const inherited of [undefined, "", "/opt/libraries with spaces:'$HOME'"]) {
      const init = inherited === undefined ? "unset LD_LIBRARY_PATH" : 'export LD_LIBRARY_PATH="$1"';
      const script = ["set -eu", init, assignment, 'printf %s "$LD_LIBRARY_PATH"'].join("\n");
      const run = spawnSync(bash, ["-c", script, "worker", inherited ?? ""], { encoding: "utf8" });
      assert.ifError(run.error);
      assert.equal(run.status, 0, run.stderr);
      assert.equal(run.stdout, install + "/memcache_hybrid/lib" + (inherited ? ":" + inherited : "") + ":/usr/local/lib/");
    }
  }
  const previous = "/opt/operator's $HOME and [brackets]";
  const bound = render(example, { MEMCACHE_INSTALL_PATH: install, LD_LIBRARY_PATH: previous });
  const worker = bound.prefill.node_commands[0].processes[0];
  const pathValue = install + "/memcache_hybrid/lib:" + previous + ":/usr/local/lib/";
  assert.equal(worker.env.LD_LIBRARY_PATH, pathValue);
  const line = worker.command.split("\n").find((entry) => entry.startsWith("export LD_LIBRARY_PATH="));
  const run = spawnSync(bash, ["-c", 'set -eu\nunset LD_LIBRARY_PATH\n' + line + '\nprintf %s "$LD_LIBRARY_PATH"'], { encoding: "utf8" });
  assert.ifError(run.error);
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.stdout, pathValue);
});
