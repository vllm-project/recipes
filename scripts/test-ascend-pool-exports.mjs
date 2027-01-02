import assert from "node:assert/strict";
import { test } from "node:test";
import Ajv from "ajv";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { defaultFeaturesFor, renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { poolClients } from "../src/lib/recipe-clients.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);

// v0.34.0rc GLM5.2.md §5.1.4, 950DT (GLM-5.3 checkpoint): two PP members, 16
// Decode ranks on two hosts, and a separate proxy host.
// https://github.com/vllm-project/vllm-ascend/blob/c8832bffa5e3276067f00523c68520e3468e1a8e/docs/source/tutorials/models/GLM5.2.md#L2425-L2429
function glmPool() {
  const recipe = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  p.select.kv_offload = "ascend_store_memcache";
  p.router_port = 8000;
  p.env = { MMC_LOCAL_CONFIG_PATH: "${MEMCACHE_CONFIG_DIR}/mmc-local.conf" };
  const devices = Array.from({ length: 8 }, (_, i) => i);
  const prefill = ["p0", "p1"].map((host, rank) => ({
    id: host, host, group: "prefill_pp", node_rank: rank, dp_start: 0, local_dp: 1, devices,
    ...(rank ? { headless: true } : { http_port: 8000 }), lookup_id: "520",
  }));
  const decode = Array.from({ length: 16 }, (_, rank) => ({
    id: "rank" + rank, host: rank < 8 ? "d0" : "d1", dp_start: rank, local_dp: 1,
    devices: [rank % 8], http_port: 8000 + rank % 8, lookup_id: String(600 + rank),
  }));
  const kvConfig = (producer) => {
    const kv_role = producer ? "kv_producer" : "kv_consumer";
    const kv_port = producer ? 29100 : 29200;
    const connectors = [
      { kv_connector: "MooncakeConnectorV2", kv_role, kv_port, kv_connector_extra_config: {
        use_ascend_direct: true, use_layerwise: true,
        prefill: { dp_size: 1, tp_size: 1, pcp_size: 8, pp_size: 2, pp_layer_partition: "42,36" },
        decode: { tp_size: 1, dp_size: 16 },
      }, ...(!producer && { kv_load_failure_policy: "fail" }) },
      { kv_connector: "AscendStoreConnector", kv_role, kv_connector_extra_config: { backend: "memcache", use_layerwise: producer } },
    ];
    if (!producer) connectors.push({ kv_connector: "PreemptOffloadConnector", kv_role,
      kv_connector_extra_config: { cpu_bytes_to_use_per_rank: 4294967296 } });
    return JSON.stringify({ kv_connector: "MultiConnector", kv_role, kv_port, engine_id: producer ? "0" : "2",
      kv_load_failure_policy: "fail", kv_connector_extra_config: { connectors } });
  };
  p.roles = {
    prefill: { parallelism: "tp", tp: 1, pp: 2, pcp: 8, processes: prefill, args: ["--kv-transfer-config", kvConfig(true)] },
    decode: { parallelism: "dep", tp: 1, rank_arg: "rank", processes: decode, args: ["--kv-transfer-config", kvConfig(false)] },
  };
  p.pd_launch = {
    hosts: ["p0", "p1", "d0", "d1", "proxy"], proxy: { host: "proxy" }, memcache_storage: "dram",
  };
  return recipe;
}

test("GLM 950DT schema, selected rendering, proxy and Markdown agree on the serving processes", () => {
  const recipe = glmPool();
  assert.ok(schema(recipe.presets), JSON.stringify(schema.errors));
  const query = new URLSearchParams({ hardware: "ascend_950dt", preset: "ascend_pd", dcp: "8" });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy);
  const r = resolved.rendering;
  assert.equal(r?.pd_launch?.backend, "ascend_store_memcache");
  assert.equal(r.prefill.pcp, 8);
  const published = renderCommand(recipe, "default", "pd_cluster", "ascend_950dt", 1, defaultFeaturesFor(recipe, "ascend_950dt", "default"),
    strategies, taxonomy, null, null, "ascend_pd", undefined, true);
  assert.deepEqual(published.router, r.router);
  assert.deepEqual(published.decode.node_commands, r.decode.node_commands);
  assert.ok(resolved.selection.adjusted.some((a) => a.param === "dcp" && a.used === 1));
  assert.deepEqual(r.router.argv.slice(r.router.argv.indexOf("--prefiller-hosts")), [
    "--prefiller-hosts", "$HOST_P0", "--prefiller-ports", "8000", "--decoder-hosts",
    ...Array(8).fill("$HOST_D0"), ...Array(8).fill("$HOST_D1"), "--decoder-ports",
    ...Array.from({ length: 16 }, (_, i) => String(8000 + i % 8)),
  ]);
  const last = r.decode.node_commands[1].processes.at(-1).serve_argv;
  const cfg = JSON.parse(last[last.indexOf("--kv-transfer-config") + 1]);
  assert.equal(last.filter((arg) => arg === "--kv-transfer-config").length, 1);
  assert.deepEqual([cfg.engine_id, cfg.kv_port, cfg.kv_load_failure_policy], ["2", 29200, "fail"]);
  const children = cfg.kv_connector_extra_config.connectors;
  assert.deepEqual(children.map((c) => c.kv_connector), ["MooncakeConnectorV2", "AscendStoreConnector", "PreemptOffloadConnector"]);
  assert.equal(children[1].kv_connector_extra_config.lookup_rpc_port, "615");
  assert.equal(children[2].kv_connector_extra_config.cpu_bytes_to_use_per_rank, 4294967296);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(recipe, resolved, { taxonomy, strategies, urls: { page, json: page + ".json" } });
  assert.ok(md.includes(`[Pool setup guide](<${taxonomy.kv_offload.ascend_store_memcache.docs_url}>)`));
  assert.match(md, /prefill_pp node rank 1 · Headless/);
  const serve = md.split("## Serve\n")[1].split("\n## ")[0];
  const commands = Array.from(serve.matchAll(/^```bash\n([\s\S]+?)\n```$/gm), (match) => match[1]);
  const workers = [...r.prefill.node_commands, ...r.decode.node_commands].flatMap((node) => node.processes);
  assert.deepEqual(commands, [...workers.map((worker) => worker.command), r.router.command]);
  assert.doesNotMatch(serve, /### (?:Preflight|Stage|All \d+ processes)|Wait for /);
});

test("clients use the proxy's listening interface and keep site-supplied values literal", () => {
  const result = { pdLaunch: { proxy: { bind: "$HOST_P0" } }, router: { host: "p0", port: 1999 },
    prefill: { processes: [{ serve_argv: ["vllm", "serve", "test/checkpoint"] }] } };
  const template = poolClients({}, result);
  assert.match(template.verify_command, /http:\/\/"\$\{HOST_P0\}":1999/);
  assert.ok(template.benchmark_command.includes('--host "${HOST_P0}"'));
  result.prefill.processes[0].serve_argv.push("--served-model-name=pool-api");
  const bound = poolClients({}, result, { "hosts.p0.address": "10.0.0.8" });
  assert.equal(bound.model_id, "pool-api");
  assert.ok(bound.verify_command.includes('"model": "pool-api"'));
  assert.ok(bound.benchmark_command.includes("--model test/checkpoint "));
  assert.ok(bound.benchmark_command.includes("--served-model-name pool-api"));
  assert.ok(bound.verify_command.includes("http://10.0.0.8:1999/"));
  const literal = poolClients({}, result, { "hosts.p0.address": "$OPERATOR_TEXT" });
  assert.ok(literal.benchmark_command.includes("--host '$OPERATOR_TEXT'"));
});

// The v0.34.0rc layerwise transfer guide uses the Decode-first callback proxy;
// the GLM model page above prints the standard proxy for the same live push.
test("the layerwise proxy advertises a reachable callback address for live push", () => {
  const recipe = glmPool();
  const proxy = recipe.presets.ascend_pd.pd_launch.proxy;
  Object.assign(proxy, { mode: "layerwise", bind: "$HOST_PROXY" });
  const render = (poolInputs) => renderCommand(recipe, "default", "pd_cluster", "ascend_950dt", 1, [],
    strategies, taxonomy, null, null, "ascend_pd", undefined, true, { poolInputs });
  const result = render({ "hosts.proxy.address": "192.0.2.22" });
  assert.match(result.router.argv[1], /\/load_balance_proxy_layerwise_server_example\.py$/);
  assert.equal(result.router.bind, "192.0.2.22");
  assert.equal(result.clients.host, "192.0.2.22");
  assert.throws(() => render({ "hosts.proxy.address": "0.0.0.0" }), /reachable/);
  proxy.args = ["--workers", "2"];
  assert.throws(() => render(), /--workers/);
});

test("pool clients give a reasoning deployment a larger token budget", () => {
  const worker = (...extra) => ({ processes: [{ serve_argv: ["vllm", "serve", "test/checkpoint", ...extra] }] });
  const budget = (prefill, decode) => {
    const result = { pdLaunch: { proxy: {} }, router: { host: "p0", port: 1999 }, prefill, decode };
    return Number(/"max_tokens":\s*(\d+)/.exec(poolClients({}, result).verify_command)[1]);
  };
  assert.equal(budget(worker(), worker()), 16);
  assert.equal(budget(worker("--reasoning-parser", "qwen3"), worker()), 1024);
  assert.equal(budget(worker(), worker("--reasoning-parser=qwen3")), 1024);
});
