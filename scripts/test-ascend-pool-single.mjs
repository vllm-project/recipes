import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { contentDir } from "../src/lib/content-root.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();
const deepseek = "deepseek-ai/DeepSeek-V4.1-Flash";
const qwen = "Qwen/Qwen3.8-27B";
const expected = [
  { model: deepseek, preset: "ascend_a2_mooncake_single", hardware: "ascend_910b", variant: "ascend_a2_w4a8_single",
    backend: "mooncake", tp: 8, dp: 1, lookup: "0", layerwise: false },
  { model: deepseek, preset: "ascend_a3_memcache_single", hardware: "ascend_910c", variant: "ascend_a3_w4a8",
    backend: "memcache", tp: 4, dp: 4, lookup: "1", layerwise: false },
  { model: qwen, preset: "ascend_a3_layerwise_memcache_single", hardware: "ascend_910c", variant: "ascend_w8a8",
    backend: "memcache", tp: 2, dp: 1, lookup: "1", layerwise: true },
];

function loadRecipe(model) {
  const recipe = yaml.load(fs.readFileSync(path.join(contentDir(), "models", model + ".yaml"), "utf8"));
  return { ...recipe, hf_id: model };
}

function select(recipe, lane, query = {}, poolInputs) {
  return resolveSelection(recipe, new URLSearchParams({
    hardware: lane.hardware, variant: lane.variant, strategy: "single_node_tp",
    kv_offload: "ascend_store_" + lane.backend, ...query,
  }), strategies, taxonomy, { poolInputs });
}

function flag(argv, key, fallback) {
  const at = argv.indexOf(key);
  return at === -1 ? fallback : argv[at + 1];
}

for (const lane of expected) test("single-engine nightly selection and publication: " + lane.preset, () => {
  const recipe = loadRecipe(lane.model);
  const resolved = select(recipe, lane);
  const { rendering, selection } = resolved;
  assert.equal(selection.preset, lane.preset);
  assert.equal(rendering.deploy_type, "single_node");
  assert.equal(rendering.node_count, 1);
  assert.equal(rendering.kv_offload, "ascend_store_" + lane.backend);
  for (const key of ["pd_launch", "prefill", "decode", "router"]) assert.equal(rendering[key], undefined);
  const argv = rendering.single_engine_pool.serve_argv;
  assert.deepEqual(argv.slice(0, 2), ["vllm", "serve"]);
  assert.equal(argv.filter((token) => token === "--kv-transfer-config").length, 1);
  assert.deepEqual(JSON.parse(flag(argv, "--kv-transfer-config")), {
    kv_connector: "AscendStoreConnector", kv_role: "kv_both",
    kv_connector_extra_config: { backend: lane.backend, lookup_rpc_port: lane.lookup, use_layerwise: lane.layerwise },
  });
  assert.equal(flag(argv, "--tensor-parallel-size"), String(lane.tp));
  assert.equal(flag(argv, "--data-parallel-size", "1"), String(lane.dp));
  if (lane.model === qwen) {
    assert.equal(flag(argv, "--mamba-cache-mode"), "align");
    assert.ok(argv.includes("--enable-prefix-caching"));
  } else {
    assert.ok(argv.includes("--no-enable-prefix-caching"));
    assert.ok(argv.includes("--enable-expert-parallel"));
    if (lane.backend === "mooncake") {
      assert.deepEqual(JSON.parse(flag(argv, "--engram-config")), { cpu_offload: true, dp_shared_memory: false });
      const ssd = select(recipe, lane, { point: "ssd" }).rendering;
      assert.equal(ssd.env.MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES, "107374182400");
      assert.equal(rendering.env.MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES, undefined);
    }
  }
  const page = "https://recipes.vllm.ai/" + lane.model;
  const markdown = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(markdown.includes(rendering.command));
  assert.ok(markdown.includes(`[Pool setup guide](<${rendering.single_engine_pool.setup_url}>)`));
  const publicDir = process.env.RECIPES_PUBLIC_DIR || "public";
  const file = path.join(publicDir, lane.model, "presets", lane.preset + ".json");
  const published = JSON.parse(fs.readFileSync(file, "utf8"));
  assert.deepEqual(published.points[published.default_point || "default"].argv, rendering.argv);
  assert.deepEqual(rendering.argv, ["bash", "-c", rendering.command]);
  const off = select(recipe, lane, { preset: lane.preset, kv_offload: "off" });
  assert.equal(off.selection.strategy, "single_node_tp");
  assert.equal(off.rendering.deploy_type, "single_node");
  assert.equal(off.rendering.single_engine_pool, undefined);
  assert.equal(off.rendering.argv.includes("--kv-transfer-config"), false);
});

test("the existing TEP and DEP strategies can opt in independently", () => {
  for (const [index, strategy] of ["single_node_tep", "single_node_dep"].entries()) {
    const lane = expected[index];
    const recipe = loadRecipe(lane.model);
    const preset = recipe.presets[lane.preset];
    preset.strategy = strategy;
    delete preset.tp; // TEP uses the full node. DEP accepts native TP width in args.
    if (strategy === "single_node_dep") preset.args.push("--tensor-parallel-size", "4");
    recipe.strategy_hardware[strategy][lane.hardware] = "supported";
    const actual = select(recipe, lane, { strategy });
    assert.equal(actual.selection.strategy, strategy);
    assert.equal(actual.selection.preset, lane.preset);
    const argv = actual.rendering.single_engine_pool.serve_argv;
    assert.equal(flag(argv, "--tensor-parallel-size"), String(lane.tp));
    assert.equal(flag(argv, "--data-parallel-size", "1"), String(lane.dp));
    assert.equal(JSON.parse(flag(argv, "--kv-transfer-config")).kv_role, "kv_both");
    assert.equal(actual.rendering.pd_launch, undefined);
    assert.equal(actual.rendering.router, undefined);
    assert.equal(select(recipe, lane).rendering?.single_engine_pool, undefined, "TP has no pool preset");
  }
});

test("single-engine Memcache checks the selected INI before the worker starts", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "single engine's pool-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, "local.conf").replaceAll("\\", "/");
  fs.writeFileSync(path.join(dir, "vllm"), "#!/bin/sh\necho worker-started\n", { mode: 0o755 });
  if (process.platform === "win32") fs.writeFileSync(path.join(dir, "python3"), '#!/bin/sh\nexec python "$@"\n');
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  const lane = expected[1];
  const recipe = loadRecipe(lane.model);
  const config = recipe.presets[lane.preset].single_engine_pool;
  const run = (text) => {
    fs.writeFileSync(file, text);
    const { rendering } = select(recipe, lane, {}, { MMC_LOCAL_CONFIG_PATH: file });
    const result = spawnSync(bash, rendering.argv.slice(1), {
      env: { ...process.env, PATH: dir + path.delimiter + process.env.PATH }, encoding: "utf8", timeout: 10000,
    });
    assert.ifError(result.error);
    assert.equal(fs.readFileSync(file, "utf8"), text);
    return result;
  };
  const dram = "ock.mmc.local_service.protocol=device_sdma\nock.mmc.local_service.dram.size=6GB\n";
  const key = "ubsio.standalone.force_new_disk=";
  const ok = run(dram);
  assert.equal(ok.status, 0, ok.stderr);
  assert.match(ok.stdout, /worker-started/);
  delete config.memcache_storage; // SSD reuse is the default.
  for (const contents of [dram, key + "true", key + "unknown", key + "false\n" + key + "false"]) {
    const failed = run(contents);
    assert.notEqual(failed.status, 0);
    assert.match(failed.stderr, /force_new_disk/);
    assert.doesNotMatch(failed.stdout, /worker-started/);
  }
  const safe = run(key + "false\n");
  assert.equal(safe.status, 0, safe.stderr);
  assert.match(safe.stdout, /worker-started/);
});

test("single-engine Store replaces inherited connectors and rejects incompatible preset edits", () => {
  const lane = expected[1];
  const recipe = loadRecipe(lane.model);
  recipe.model.base_args = [...(recipe.model.base_args || []), '--kv_transfer_config={"kv_connector":"Other"}'];
  const publish = () => renderCommand(recipe, lane.variant, "single_node_tp", lane.hardware, 1, [],
    strategies, taxonomy, null, null, lane.preset, null, true);
  const rendered = publish();
  const argv = rendered.single_engine_pool.serve_argv;
  assert.deepEqual(argv.filter((arg) => /^--kv[-_]transfer[-_]config(?:=|$)/.test(arg)), ["--kv-transfer-config"]);
  assert.equal(JSON.parse(flag(argv, "--kv-transfer-config")).kv_connector, "AscendStoreConnector");
  assert.deepEqual(rendered.argv, ["bash", "-c", rendered.single_engine_pool.preflight_command + "\n" + rendered.single_engine_pool.launch_command]);
  const preset = recipe.presets[lane.preset];
  for (const edit of [{ kv_role: "kv_producer" }, { kv_connector_extra_config: { backend: "mooncake" } }]) {
    preset.json_args = { ...preset.json_args, "--kv-transfer-config": edit };
    assert.throws(publish, /single_engine_pool requires one --kv-transfer-config/);
  }
});

test("single-engine verify and benchmark exports use the worker's served alias and port", () => {
  const lane = expected[1];
  const recipe = loadRecipe(lane.model);
  recipe.presets[lane.preset].args.push("--served-model-name", "ds41-pool", "--port", "9099");
  recipe.client = { endpoint: "/v1/completions", request_body: { prompt: "hello" },
    benchmark: { backend: "openai", dataset_name: "random" } };
  const resolved = select(recipe, lane);
  const { clients } = resolved.rendering;
  assert.equal(clients.model_id, "ds41-pool");
  assert.equal(clients.port, "9099");
  assert.match(clients.verify_command, /http:\/\/localhost:9099\/v1\/completions/);
  assert.match(clients.verify_command, /"model": "ds41-pool"/);
  assert.match(clients.benchmark_command, /--model ds41-pool/);
  assert.match(clients.benchmark_command, /--port 9099/);
  const page = "https://recipes.vllm.ai/" + lane.model;
  const markdown = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(markdown.includes(clients.verify_command));
  assert.ok(markdown.includes(clients.benchmark_command));
});
