import assert from "node:assert/strict";
import { test } from "node:test";
import Ajv from "ajv";
import { effectivePreset, validatePresets } from "../src/lib/recipe-presets.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe } from "./fixtures/ascend-pd.mjs";
import { memcachePdPreset } from "./fixtures/ascend-pool.mjs";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
const errors = (r) => validatePresets(r, taxonomy, r.compatible_strategies, [], strategies.pd_cluster.connectors);

test("the router list belongs to a preset and contains unique Ascend router keys", () => {
  const { hf_id: _id, ...recipe } = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  p.select.pd_router = "motor";
  p.supported_pd_routers = ["ascend", "motor"];
  assert.ok(validate(recipe), JSON.stringify(validate.errors));
  for (const invalid of [[], ["motor", "motor"], ["vllm"], ["unknown"], "motor"]) {
    p.supported_pd_routers = invalid;
    assert.equal(validate(recipe), false, JSON.stringify(invalid));
  }
  delete p.supported_pd_routers;
  p.points = { small: { label: "Small", supported_pd_routers: ["motor"] } };
  assert.equal(validate(recipe), false);
});

test("direct PD and fixed pool presets can default to Motor or offer it on a point", () => {
  const { hf_id: _id, ...recipe } = ascendPdRecipe();
  recipe.presets.pool = memcachePdPreset();
  for (const p of Object.values(recipe.presets)) p.select.pd_router = "motor";
  assert.ok(validate(recipe), JSON.stringify(validate.errors));
  assert.deepEqual(errors(recipe), []);
  for (const p of Object.values(recipe.presets)) {
    p.select.pd_router = "ascend";
    p.supported_pd_routers = ["ascend", "motor"];
    p.points = { tuned: { label: "Tuned", select: { pd_router: "motor" } } };
    const active = effectivePreset(p, "tuned");
    assert.deepEqual(active.supported_pd_routers, p.supported_pd_routers);
    assert.equal(active.select.pd_connector, "mooncake_ascend");
  }
  assert.deepEqual(errors(recipe), []);
});

test("Motor requires Huawei PD and Mooncake (Ascend), even as an alternate router", () => {
  for (const alternate of [false, true]) {
    const recipe = ascendPdRecipe();
    const p = recipe.presets.ascend_pd;
    if (alternate) p.supported_pd_routers = ["ascend", "motor"];
    else p.select.pd_router = "motor";
    p.hardware = "h200";
    assert.match(errors(recipe).join("\n"), /Huawei pd_cluster/);
    p.hardware = "ascend_950dt";
    p.strategy = "single_node_tp";
    assert.match(errors(recipe).join("\n"), /Huawei pd_cluster/);
    p.strategy = "pd_cluster";
    delete p.select.pd_connector;
    assert.match(errors(recipe).join("\n"), /pd_connector: .*mooncake_ascend/);
    p.select.pd_connector = "mooncake_ascend";
    p.points = { bad: { label: "Bad", select: { pd_connector: "nixl" } } };
    assert.match(errors(recipe).join("\n"), /points.bad.select.pd_connector: .*mooncake_ascend/);
  }
});

test("preset and point defaults must belong to the declared router list", () => {
  const recipe = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  p.supported_pd_routers = ["motor"];
  assert.match(errors(recipe).join("\n"), /select.pd_router: .*supported_pd_routers/);
  delete p.select;
  assert.match(errors(recipe).join("\n"), /select.pd_router: .*supported_pd_routers/);
  p.select = { pd_router: "motor", pd_connector: "mooncake_ascend" };
  p.points = { bad: { label: "Bad", select: { pd_router: "ascend" } } };
  assert.match(errors(recipe).join("\n"), /points.bad.select.pd_router: .*supported_pd_routers/);
});

test("only Motor-enabled Huawei presets can configure the Coordinator", () => {
  const { hf_id: _id, ...recipe } = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  p.coordinator = { bind: "$PREFILL_NODE_1", startup_timeout: 1800 };
  assert.match(errors(recipe).join("\n"), /coordinator.*Motor/);
  p.supported_pd_routers = ["ascend", "motor"];
  assert.ok(validate(recipe), JSON.stringify(validate.errors));
  assert.deepEqual(errors(recipe), []);
  for (const bind of ["127.1", "256.0.0.1", "host.example", "$HOST_P", "$DECODE_NODE_5", "$PD_WORKER_HOST", "$(pwd)"]) {
    p.coordinator.bind = bind;
    assert.match(errors(recipe).join("\n"), /coordinator.bind/, bind);
  }
  for (const options of [{}, { bind: 0 }, { startup_timeout: "120" }, { startup_timeout: 0 },
    { startup_timeout: 0.5 }, { config: {} }, { config: "config.json" },
    { config: { api_config: { coordinator_api_host: "0.0.0.0" } } },
    { config: { api_config: { coordinator_api_infer_port: 8000 } } },
    { config: { api_config: { coordinator_obs_port: 65536 } } },
    { config: { inference_workers_config: { worker_metaserver_base_port: 65533 } } }]) {
    p.coordinator = options;
    assert.equal(validate(recipe), false, JSON.stringify(options));
  }
});

test("point overrides preserve Coordinator defaults and validate effective port conflicts", () => {
  const { hf_id: _id, ...recipe } = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  p.select.pd_router = "motor";
  p.coordinator = { startup_timeout: 1500, config: {
    api_config: { coordinator_obs_port: 18082, coordinator_api_mgmt_port: 18081 },
    inference_workers_config: { worker_metaserver_base_port: 18090 },
  } };
  p.points = { tuned: { label: "Tuned", router_port: 18085,
    coordinator: { config: { api_config: { coordinator_obs_port: 18083 } } } } };
  assert.ok(validate(recipe), JSON.stringify(validate.errors));
  assert.deepEqual(errors(recipe), []);
  const effective = effectivePreset(p, "tuned").coordinator;
  assert.equal(effective.startup_timeout, 1500);
  assert.deepEqual(effective.config.api_config, { coordinator_obs_port: 18083, coordinator_api_mgmt_port: 18081 });
  assert.equal(p.coordinator.config.api_config.coordinator_obs_port, 18082);
  for (const port of [18081, 18085, 18093]) {
    p.points.tuned.coordinator.config.api_config.coordinator_obs_port = port;
    assert.match(errors(recipe).join("\n"), /points.tuned: coordinator.config.*conflict/);
  }
});
