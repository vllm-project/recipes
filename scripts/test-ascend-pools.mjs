import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { contentDir } from "../src/lib/content-root.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { validatePresets } from "../src/lib/recipe-presets.js";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const qwen = "Qwen/Qwen3.8-Flash-Next";
const minimax = "MiniMaxAI/MiniMax-M3.1-Flash";
const memcache = "ascend_store_memcache";
const mooncake = "ascend_store_mooncake";
const publicDir = process.env.RECIPES_PUBLIC_DIR || "public";

// Expected process counts, rank cuts and endpoints transcribed from the
// v0.32.0rc service commands independently of the fixture layouts.
const lanes = [
  { model: qwen, chip: "ascend_910b", backend: memcache, hosts: 2,
    ports: [[25568], [25569]], dp: [1, 4], tp: [4, 2], pp: [2, 1], proxy: 25570 },
  { model: qwen, chip: "ascend_910c", backend: memcache, hosts: 1,
    ports: [[25568], [25569]], dp: [2, 4], tp: [2, 2], pp: [2, 1], proxy: 25570 },
  { model: qwen, chip: "ascend_950dt", backend: memcache, hosts: 1,
    ports: [[8247], [8248]], dp: [2, 2], tp: [2, 2], pp: [1, 1], proxy: 8249 },
  { model: minimax, chip: "ascend_910c", backend: mooncake, hosts: 3,
    ports: [[19100], [19200,19201,19202,19203,19300,19301,19302,19303]], dp: [1, 8], tp: [4, 4], pp: [4, 1], proxy: 19080 },
  { model: minimax, chip: "ascend_950dt_8x", backend: mooncake, hosts: 3,
    ports: [[31050], [31060,31060]], dp: [1, 4], tp: [4, 4], pp: [2, 1], proxy: 19080 },
];

function fixture(lane) {
  const recipe = yaml.load(fs.readFileSync(path.join(contentDir(), "models", lane.model + ".yaml"), "utf8"));
  recipe.hf_id = lane.model;
  const fits = Object.entries(recipe.presets).filter(([, p]) => p.hardware === lane.chip && p.select?.kv_offload === lane.backend);
  assert.equal(fits.length, 1, `Expected one ${lane.chip} / ${lane.backend} preset in the example channel`);
  const [key, p] = fits[0];
  const query = new URLSearchParams({ hardware: lane.chip, variant: p.variants[0], strategy: "pd_cluster", kv_offload: lane.backend });
  return { recipe, key, query };
}

function option(argv, flag) {
  const at = argv.indexOf(flag);
  assert.notEqual(at, -1, flag);
  return argv[at + 1];
}

for (const lane of lanes) test(lane.model + " on " + lane.chip, () => {
  const { recipe, key, query } = fixture(lane);
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const { selection, rendering } = resolved;
  assert.equal(selection.preset, key);
  assert.equal(rendering.node_count, lane.hosts);
  assert.equal(rendering.pd_launch.backend, lane.backend);
  assert.equal(rendering.pd_connector, "mooncake_ascend");
  assert.equal(rendering.router.port, lane.proxy);
  const stages = rendering.pd_launch.stages;
  assert.deepEqual(stages.at(-1).start, ["proxy"]);
  if (lane.backend === mooncake && lane.chip === "ascend_910c") {
    assert.equal(stages[0].wait.log_contains, "Started DP Coordinator process");
    assert.equal(stages[0].start.length, 4);
    assert.equal(stages[1].wait.http_ready.length, 8);
  } else if (lane.backend === memcache && lane.chip === "ascend_950dt") {
    assert.deepEqual(stages.map((stage) => stage.start), [["p"], ["d"], ["proxy"]]);
  }
  const published = JSON.parse(fs.readFileSync(path.join(publicDir, lane.model, "presets", key + ".json"), "utf8")).points.default;
  const page = "https://recipes.vllm.ai/" + lane.model;
  const md = selectionMarkdown(recipe, resolved, { taxonomy, strategies, urls: { page, json: page + ".json" } });
  const guide = new URL(published.pd_launch.setup_url);
  assert.equal(guide.pathname, "/projects/ascend/en/v0.32.0rc/tutorials/models/" + lane.model.split("/")[1] + ".html");
  assert.equal(guide.hash, lane.backend === mooncake ? "#541-prerequisites" : "#43-docker-for-three-tier-pd-pooling");
  assert.ok(md.includes(`[Pool setup guide](<${guide.href}>)`));
  assert.deepEqual(published.router.argv, rendering.router.argv);
  const workers = [...rendering.prefill.node_commands, ...rendering.decode.node_commands].flatMap((n) => n.instances);
  const byId = new Map(workers.map((i) => [i.id, i.command]));
  byId.set("proxy", rendering.router.command);
  const serve = md.split("## Serve\n")[1].split("\n## ")[0];
  const commands = Array.from(serve.matchAll(/^```bash\n([\s\S]+?)\n```$/gm), (match) => match[1]);
  assert.deepEqual(commands, stages.flatMap((stage) => (stage.start || []).map((id) => byId.get(id))));
  assert.doesNotMatch(serve, /^### (?:Preflight|Stage|All \d+ processes)/m);
  if (lane.backend === mooncake && lane.chip === "ascend_910c") {
    assert.equal(serve.split("Started DP Coordinator process").length - 1, 1);
  }

  for (const [side, role] of ["prefill", "decode"].entries()) {
    const kvRole = side === 0 ? "kv_producer" : "kv_consumer";
    const r = rendering[role], nodes = r.node_commands, instances = nodes.flatMap((n) => n.instances);
    assert.deepEqual(nodes, published[role].node_commands);
    assert.deepEqual([r.tp,r.pp,r.dpSize], [lane.tp[side],lane.pp[side],lane.dp[side]]);
    assert.deepEqual(instances.map((i) => i.http_port), lane.ports[side]);
    assert.equal(nodes.length, new Set(instances.map((i) => i.host)).size);
    const portFlag = side ? "--decoder-ports" : "--prefiller-ports";
    const at = rendering.router.argv.indexOf(portFlag);
    assert.ok(at >= 0);
    assert.deepEqual(rendering.router.argv.slice(at + 1, at + 1 + instances.length), lane.ports[side].map(String));
    for (const node of nodes) {
      assert.ok(node.command);
      assert.equal(node.docker_command, undefined);
    }
    for (const [index, i] of instances.entries()) {
      const a = i.serve_argv;
      assert.deepEqual(a.slice(0,2), ["vllm","serve"]);
      assert.equal(a.filter((t) => t === "--kv-transfer-config").length, 1);
      assert.equal(option(a,"--port"), String(i.http_port));
      assert.equal(i.env.ASCEND_RT_VISIBLE_DEVICES, i.devices.join(","));
      assert.equal(String(i.env.PYTHONHASHSEED), "0");
      const config = JSON.parse(option(a,"--kv-transfer-config"));
      const [transfer, store] = config.kv_connector_extra_config.connectors;
      assert.deepEqual([config.kv_role, transfer.kv_role, store.kv_role], [kvRole,kvRole,kvRole]);
      assert.equal(config.kv_connector, "MultiConnector");
      assert.equal(store.kv_connector, "AscendStoreConnector");
      assert.equal(store.kv_connector_extra_config.backend, lane.backend === memcache ? "memcache" : "mooncake");
      assert.equal(transfer.kv_connector, lane.backend === memcache ? "MooncakeConnectorV2" : "MooncakeConnectorV1");
      const isA3 = lane.chip === "ascend_910c";
      const spec = JSON.parse(option(a, "--speculative-config"));
      let kvPort, lookup;
      if (lane.backend === memcache) {
        const is950 = lane.chip === "ascend_950dt";
        assert.deepEqual(spec, { method: "qwen3_5_mtp", num_speculative_tokens: 3,
          ...(!is950 || side === 1 ? { enforce_eager: side === 0 } : {}) });
        if (is950) assert.equal(option(a, "--tool-call-parser"), "qwen3_coder");
        kvPort = is950 ? ["32470","32480"][side] : [32600,32700][side];
        lookup = is950 ? ["0","1"][side] : ["qwen38_pool_p","qwen38_pool_d"][side];
        assert.equal(store.kv_connector_extra_config.use_layerwise, false);
        if (is950) assert.equal(option(a, "--data-parallel-rpc-port"), ["29770","29780"][side]);
        const start = lane.hosts === 1 && side === 1 ? (is950 ? 4 : 8) : 0;
        assert.deepEqual(i.devices, Array.from({ length: is950 ? 4 : 8 }, (_, j) => start + j));
      } else {
        assert.equal(a[2], isA3 ? "/models/MiniMax-M3.1-Flash-W8A8" : "/models/MiniMax-M3.1-Flash-W8A8-MXFP8");
        assert.equal(spec.method, "dspark");
        assert.equal(spec.num_speculative_tokens, 7);
        if (isA3) assert.deepEqual([spec.kv_cache_dtype, spec.enforce_eager], ["bfloat16", side === 0]);
        kvPort = isA3 ? (side ? (index < 4 ? 25000 : 26000) + (index % 4) * 32 : 24000) : (side ? 26900 : 30000);
        lookup = side ? 37100 + (isA3 ? index : 2*index) : 37000;
        if (side) assert.equal(option(a, isA3 ? "--data-parallel-rank" : "--data-parallel-start-rank"), String(isA3 ? index : 2*index));
      }
      assert.equal(transfer.kv_port, kvPort);
      assert.equal(store.kv_connector_extra_config.lookup_rpc_port, lookup);
    }
  }
  if (lane.backend === mooncake && lane.chip === "ascend_950dt_8x") {
    assert.equal(option(rendering.router.argv,"--workers"), "4");
    assert.equal(option(rendering.router.argv,"--max-retries"), "0");
  }
  query.delete("kv_offload");
  query.set("preset", key);
  query.delete("strategy");
  assert.deepEqual(resolveSelection(recipe, query, strategies, taxonomy).rendering.router.argv, rendering.router.argv);
  query.set("kv_offload", "off");
  assert.ok(!resolveSelection(recipe, query, strategies, taxonomy).rendering?.pd_launch);
});

test("a backend unavailable on a model is reported and cannot activate a launch", () => {
  const { recipe, query } = fixture(lanes[0]);
  query.set("kv_offload", mooncake);
  const { selection, rendering } = resolveSelection(recipe, query, strategies, taxonomy);
  assert.ok(!rendering?.pd_launch);
  assert.ok(selection.adjusted.some((a) => a.param === "kv_offload"));
});

test("invalid layouts cannot publish a preset", () => {
  const { recipe, key } = fixture(lanes[2]);
  for (const mutate of [
    (p) => { p.shared_node = true; },
    (p) => { p.roles.decode.devices = [...p.roles.decode.instances[0].devices]; },
    (p) => { p.points = { shared: { label: "Shared host", shared_node: true } }; },
    (p) => { p.roles.decode.instances[0].devices = p.roles.prefill.instances[0].devices; },
    (p) => { p.roles.decode.instances[0].http_port = p.router_port; },
    (p) => { p.roles.decode.instances[0].lookup_id = p.roles.prefill.instances[0].lookup_id; },
    (p) => { p.roles.decode.instances[0].dp_start = 7; },
    (p) => { p.pd_launch.stages[0].start = ["absent"]; },
    (p) => { p.select.pd_router = "dynamo"; },
  ]) {
    const p = structuredClone(recipe.presets[key]);
    mutate(p);
    const errors = validatePresets({ ...recipe, presets: { [key]: p } }, taxonomy, ["pd_cluster"], [], strategies.pd_cluster.connectors);
    assert.ok(errors.some((e) => e.includes(key)), JSON.stringify(p.pd_launch));
  }
});

test("shared-host Memcache startup checks both files before executing any worker", () => {
  const lane = lanes[2];
  const { recipe, query } = fixture(lane);
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pool with space-"));
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  try {
    // Use the real local Python through a POSIX shim where Windows calls it python.
    if (process.platform === "win32") fs.writeFileSync(path.join(tmp,"python3"), '#!/bin/sh\nexec python "$@"\n');
    const { rendering } = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs: { MEMCACHE_CONFIG_DIR: tmp.replaceAll("\\","/") } });
    const [check] = rendering.pd_launch.preflight;
    assert.equal(check.paths.length, 2);
    const env = { ...process.env, PATH: tmp + path.delimiter + process.env.PATH };
    const run = () => spawnSync(bash, check.argv.slice(1), { env, encoding: "utf8", timeout: 10000 });
    const [p,d] = check.paths;
    const safe = "ubsio.standalone.force_new_disk = false\n";
    fs.writeFileSync(p,safe);
    for (const config of [null, "# missing\n", safe.replace("false","true"), safe.replace("false","unknown"), safe+safe, safe]) {
      if (config === null) fs.rmSync(d,{force:true}); else fs.writeFileSync(d,config);
      const result = run();
      assert.ifError(result.error);
      if (config === safe) assert.equal(result.status, 0, result.stderr);
      else { assert.notEqual(result.status, 0); assert.match(result.stderr, /mmc-local-d\.conf/); }
      assert.equal(fs.readFileSync(p,"utf8"), safe);
      if (config !== null) assert.equal(fs.readFileSync(d,"utf8"), config);
    }
    for (const role of ["prefill","decode"]) assert.ok(rendering[role].command.includes("mmc-local-p.conf") && rendering[role].command.includes("mmc-local-d.conf"));
  } finally {
    fs.rmSync(tmp,{recursive:true,force:true});
  }
});
