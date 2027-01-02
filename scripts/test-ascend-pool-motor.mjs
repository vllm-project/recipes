import assert from "node:assert/strict";
import { test } from "node:test";
import Ajv from "ajv";
import { poolStageTabs } from "../src/lib/pool-stage-view.js";
import { renderRecipeClients } from "../src/lib/recipe-clients.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { validatePresets } from "../src/lib/recipe-presets.js";
import { pickPdNodes, renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { presetLinkQuery } from "../src/lib/selection-params.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe, sharedAscendPdRecipe } from "./fixtures/ascend-pd.mjs";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();
const values = (argv, flag) => argv.filter((_, i) => argv[i - 1] === flag);
const chatClient = {
  endpoint: "/v1/chat/completions",
  request_body: { messages: [{ role: "user", content: "Hello" }] },
  benchmark: { backend: "openai-chat", dataset_name: "random" },
};

function strictRender(recipe, key = "ascend_pd", poolInputs) {
  const hw = recipe.presets[key].hardware;
  const nodes = pickPdNodes(taxonomy.hardware_profiles[hw], recipe.variants.default, recipe, strategies, hw, key, null, "default");
  return renderCommand(recipe, "default", "pd_cluster", hw, 1, [], strategies, taxonomy, nodes, null, key, null, true, { poolInputs });
}

function resolve(recipe, router, { key = "ascend_pd", point, poolInputs } = {}) {
  const query = new URLSearchParams(presetLinkQuery(key, recipe.presets[key], point));
  if (router) query.set("pd_router", router);
  return resolveSelection(recipe, query, strategies, taxonomy, { poolInputs });
}

test("CPCD is opt-in and preserves proxy workers, instance groups and HTTP ports", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.router_port = 19080;
  Object.assign(preset.roles.prefill, {
    nodes: 2, pp: 2,
    instances: [{ engine_id: "p0" }, { engine_id: "p1", args: ["--port", "8100"] }],
  });
  preset.roles.decode.nodes = 2;
  const original = resolve(recipe).rendering;
  assert.equal(resolve(recipe, "motor").rendering.pd_router, "ascend");

  preset.supported_pd_routers = ["ascend", "motor"];
  assert.deepEqual(resolve(recipe).rendering.router, original.router);
  const { prefill, decode, router, supported_pd_routers } = resolve(recipe, "motor").rendering;
  assert.deepEqual(supported_pd_routers, ["ascend", "motor"]);
  assert.deepEqual(prefill, original.prefill);
  assert.deepEqual(decode, original.decode);
  assert.equal(router.port, 19080);
  assert.deepEqual(values(router.argv, "--dispatch-mode"), ["cpcd"]);
  assert.deepEqual(values(router.argv, "--prefill"), ["$PREFILL_NODE_1:8001", "$PREFILL_NODE_3:8100"]);
  assert.deepEqual(values(router.argv, "--decode"), ["$DECODE_NODE_1:8002,8003;$DECODE_NODE_2:8002,8003"]);
  assert.doesNotMatch(router.command, /--config|--startup-timeout/);
  assert.doesNotMatch(router.dockerCommand, /--volume/);
});

test("declaring Motor on non-Huawei hardware cannot enable it", () => {
  const recipe = ascendPdRecipe();
  recipe.meta.hardware = { h200: "supported" };
  recipe.variants.default.supported_hardware = ["h200"];
  recipe.presets.ascend_pd.hardware = "h200";
  recipe.presets.ascend_pd.supported_pd_routers = ["ascend", "motor"];
  const { rendering } = resolve(recipe, "motor");
  assert.equal(rendering.pd_router, "vllm");
  assert.equal(rendering.supported_pd_routers, undefined);
});

function layerwiseRecipe(transfer = { kv_connector_extra_config: { use_layerwise: true } }) {
  const recipe = sharedAscendPdRecipe("ascend_950dt");
  for (const role of Object.values(recipe.presets.ascend_pd.roles)) {
    role.json_args["--kv-transfer-config"] = transfer;
  }
  return recipe;
}

test("layerwise CDP uses a reachable host and one HTTP listener per internal DP group", () => {
  const recipe = layerwiseRecipe();
  recipe.client = chatClient;
  recipe.presets.ascend_pd.select.pd_router = "motor";
  const result = resolve(recipe, "ascend");
  const { pd_router, router, clients } = result.rendering;
  assert.equal(pd_router, "motor");
  assert.deepEqual(values(router.argv, "--dispatch-mode"), ["cdp"]);
  assert.deepEqual(values(router.argv, "--host"), ["$ROUTER_HOST"]);
  assert.deepEqual(values(router.argv, "--prefill"), ["$PD_WORKER_HOST:8088"]);
  assert.deepEqual(values(router.argv, "--decode"), ["$PD_WORKER_HOST:8092"]);
  assert.ok(clients.verify_command.includes("ROUTER_HOST"));
  assert.ok(clients.benchmark_command.includes("ROUTER_HOST"));
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(recipe, result, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(md.includes(router.command));
});

test("MooncakePushConnector selects CDP without a use_layerwise flag", () => {
  const recipe = layerwiseRecipe({ kv_connector: "MooncakePushConnector" });
  recipe.presets.ascend_pd.select.pd_router = "motor";
  const { argv } = strictRender(recipe).router;
  assert.deepEqual(values(argv, "--dispatch-mode"), ["cdp"]);
  assert.deepEqual(values(argv, "--host"), ["$ROUTER_HOST"]);
});

test("strict rendering checks CDP even when Motor is the alternate router", () => {
  const recipe = layerwiseRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.supported_pd_routers = ["ascend", "motor"];
  assert.equal(strictRender(recipe).pd_router, "ascend");
  preset.coordinator = { bind: "0.0.0.0" };
  assert.throws(() => strictRender(recipe), /PD Motor/);
  preset.coordinator = { config: { inference_workers_config: { worker_metaserver_base_port: 0 } } };
  assert.throws(() => strictRender(recipe), /PD Motor/);
});

test("direct Motor requires an IPv4 address or a host in the current layout", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.select.pd_router = "motor";
  preset.coordinator = { bind: "${PREFILL_NODE_4}" };
  assert.deepEqual(values(strictRender(recipe).router.argv, "--host"), ["$PREFILL_NODE_4"]);
  for (const bind of ["coord.example.org", "192.0.2.999", "$PREFILL_NODE_999"]) {
    preset.coordinator = { bind };
    assert.throws(() => strictRender(recipe), /PD Motor/);
  }
});

test("a fixed Motor address takes precedence over a saved router endpoint", () => {
  const recipe = ascendPdRecipe();
  recipe.client = chatClient;
  const preset = recipe.presets.ascend_pd;
  preset.select.pd_router = "motor";
  const endpoints = { ROUTER_HOST: "198.51.100.45", PREFILL_NODE_1: "192.0.2.1" };
  const clients = () => renderRecipeClients(recipe, "default", strictRender(recipe), endpoints);
  assert.equal(clients().host, endpoints.ROUTER_HOST);
  preset.coordinator = { bind: "$PREFILL_NODE_1" };
  assert.equal(clients().host, endpoints.PREFILL_NODE_1);
  preset.coordinator = { bind: "192.0.2.2" };
  const fixed = clients();
  assert.ok(fixed.verify_command.includes("http://192.0.2.2:"));
  assert.ok(fixed.benchmark_command.includes("--host 192.0.2.2"));
});

test("a point selects Motor and merges Coordinator options for native and Docker commands", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.supported_pd_routers = ["ascend", "motor"];
  preset.coordinator = {
    bind: "$PREFILL_NODE_1", startup_timeout: 1500,
    config: { api_config: { coordinator_obs_port: 18082, coordinator_api_mgmt_port: 18081 } },
  };
  preset.points = {
    tuned: {
      label: "Tuned", select: { pd_router: "motor" },
      coordinator: { config: { api_config: { coordinator_obs_port: 18083 } } },
    },
  };
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  const { hf_id, ...source } = recipe;
  assert.ok(validate(source), JSON.stringify(validate.errors));
  assert.deepEqual(validatePresets(recipe, taxonomy, recipe.compatible_strategies, [], strategies.pd_cluster.connectors), []);

  const { router } = resolve(recipe, undefined, { point: "tuned" }).rendering;
  assert.deepEqual(values(router.argv, "--host"), ["$PREFILL_NODE_1"]);
  assert.deepEqual(values(router.argv, "--startup-timeout"), ["1500"]);
  assert.deepEqual(router.config.api_config, { coordinator_obs_port: 18083, coordinator_api_mgmt_port: 18081 });
  const json = JSON.stringify(router.config, null, 2);
  assert.ok(router.command.includes(json));
  assert.ok(router.dockerCommand.includes(json));
  assert.deepEqual(values(router.argv, "--config"), ["./coord-ports.json"]);
  assert.ok(router.dockerCommand.includes("/coord-ports.json:/etc/coord-ports.json:ro"));
  assert.ok(router.dockerCommand.includes("--entrypoint python3 example/ascend:fixture -m coord"));
  assert.ok(router.dockerCommand.includes("--config /etc/coord-ports.json"));
  assert.equal(resolve(recipe, "ascend", { point: "tuned" }).rendering.pd_router, "ascend");
});

test("fixed pd_launch inherits proxy.bind and applies overrides only to the Coordinator and its clients", () => {
  const recipe = poolRecipe();
  const preset = recipe.presets.pd;
  preset.pd_launch.proxy.bind = "127.0.0.1";
  preset.pd_launch.proxy.args = ["--workers", "4"];
  const poolInputs = { "hosts.pd0.address": "192.0.2.10" };
  const render = (router) => resolve(recipe, router, { key: "pd", poolInputs }).rendering;
  const original = render();
  assert.deepEqual(render("motor"), original);

  preset.supported_pd_routers = ["ascend", "motor"];
  assert.equal(render("motor").router.bind, "127.0.0.1");
  const config = { inference_workers_config: { worker_metaserver_base_port: 18090 } };
  preset.coordinator = { bind: "$HOST_PD0", startup_timeout: 1800, config };
  const result = render("motor");
  const { pd_launch, router, clients } = result;
  assert.deepEqual(result.prefill, original.prefill);
  assert.deepEqual(result.decode, original.decode);
  assert.deepEqual(pd_launch.stages, original.pd_launch.stages);
  assert.equal(poolStageTabs(pd_launch, result).at(-1).command, router.command);
  assert.deepEqual(values(router.argv, "--host"), ["192.0.2.10"]);
  assert.deepEqual(values(router.argv, "--prefill"), ["192.0.2.10:8000"]);
  assert.deepEqual(values(router.argv, "--decode"), ["192.0.2.10:8001"]);
  assert.deepEqual(values(router.argv, "--startup-timeout"), ["1800"]);
  assert.deepEqual(router.config, config);
  assert.doesNotMatch(router.command, /--workers|proxy_server/);
  assert.ok(clients.verify_command.includes("http://192.0.2.10:9000/"));
  assert.ok(clients.benchmark_command.includes("--host 192.0.2.10"));
  assert.deepEqual(render("ascend").router, original.router);
});

test("a pool Coordinator cannot bind to another host even after address substitution", () => {
  const recipe = poolRecipe();
  const preset = recipe.presets.pd;
  preset.pd_launch.hosts.push("pd1");
  preset.roles.decode.processes[0].host = "pd1";
  preset.select.pd_router = "motor";
  preset.coordinator = { bind: "$HOST_PD1" };
  assert.throws(() => strictRender(recipe, "pd", { "hosts.pd1.address": "192.0.2.2" }), /bind/);
});
