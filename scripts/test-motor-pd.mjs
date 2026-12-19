import assert from "node:assert/strict";
import { test } from "node:test";
import { pdConnectorUnavailableReason, pdLayoutRouters } from "../src/lib/command-synthesis.js";
import { presetLinkQuery } from "../src/lib/selection-params.js";
import { pdInstanceTransfer } from "../src/lib/pd-instances.js";
import { getAllRecipes } from "../src/lib/recipes.js";
import { buildVariantRendering, renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { validatePresets } from "../src/lib/recipe-presets.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();

function fixture(roles, select = {}) {
  return {
    hf_id: "zai-org/GLM-5.2",
    model: { model_id: "test/Ascend-Motor", architecture: "moe" },
    meta: { hardware: { ascend_950dt: "supported" } },
    variants: { default: { precision: "int8", vram_minimum_gb: 64, supported_hardware: ["ascend_950dt"] } },
    compatible_strategies: ["single_node_tp", "multi_node_dep", "pd_cluster"],
    presets: {
      motor: {
        hardware: "ascend_950dt",
        strategy: "pd_cluster",
        select: { pd_router: "motor", pd_connector: "mooncake_ascend", ...select },
        args: ["--port", "8000"],
        roles,
      },
    },
  };
}

function render(recipe) {
  return renderCommand(recipe, "default", "pd_cluster", "ascend_950dt", 2, [], strategies, taxonomy,
    recipe.presets.motor.roles, null, "motor", undefined, true);
}

function values(argv, flag) {
  return argv.reduce((out, value, index) => (argv[index - 1] === flag ? [...out, value] : out), []);
}

test("the Motor coordinator registers one prefill and one decode endpoint", () => {
  const recipe = fixture({
    prefill: { nodes: 1, parallelism: "tp", tp: 8 },
    decode: { nodes: 1, parallelism: "tp", tp: 8 },
  });
  const result = render(recipe);
  assert.equal(result.pd_router, "motor");
  assert.equal(result.router_unavailable_reason, undefined);
  assert.deepEqual(result.router.argv.slice(0, 5), ["python3", "-m", "coord", "--host", "0.0.0.0"]);
  assert.deepEqual(values(result.router.argv, "--prefill"), ["$PREFILL_NODE_1:8000"]);
  assert.deepEqual(values(result.router.argv, "--decode"), ["$DECODE_NODE_1:8000"]);
  assert.match(result.router.command, /^python3 -m coord /);
});

test("independent prefill instances become one --prefill flag each", () => {
  const recipe = fixture({
    prefill: {
      nodes: 1, parallelism: "tp", tp: 8,
      instances: [{ engine_id: "p0" }, { engine_id: "p1" }],
    },
    decode: { nodes: 1, parallelism: "dep", tp: 1 },
  });
  const result = render(recipe);
  assert.deepEqual(values(result.router.argv, "--prefill"), [
    "$PREFILL_NODE_1:8000",
    "$PREFILL_NODE_2:8000",
  ]);
});

test("one decode instance across two hosts joins hosts with semicolons", () => {
  const recipe = fixture({
    prefill: { nodes: 1, parallelism: "dep", tp: 1 },
    decode: { nodes: 2, parallelism: "dep", dp: 2, tp: 1, data_parallel_lb: "external" },
  });
  const result = render(recipe);
  assert.deepEqual(values(result.router.argv, "--decode"), [
    "$DECODE_NODE_1:8000;$DECODE_NODE_2:8000",
  ]);
});

test("cdp adds --dispatch-mode and a concrete router host", () => {
  const recipe = fixture({
    prefill: { nodes: 1, parallelism: "dep", tp: 1 },
    decode: { nodes: 1, parallelism: "dep", tp: 1 },
  }, { dispatch_mode: "cdp" });
  const result = render(recipe);
  const argv = result.router.argv;
  assert.equal(argv[argv.indexOf("--host") + 1], "$ROUTER_HOST");
  assert.equal(argv[argv.indexOf("--dispatch-mode") + 1], "cdp");
});

test("layerwise Mooncake uses CDP when switching from an Ascend preset", () => {
  const role = {
    nodes: 1, parallelism: "tp", tp: 8,
    json_args: { "--kv-transfer-config": { kv_connector_extra_config: { use_layerwise: true } } },
  };
  const recipe = fixture({ prefill: role, decode: role }, { pd_router: "ascend" });
  const result = renderCommand(recipe, "default", "pd_cluster", "ascend_950dt", 2, [], strategies, taxonomy,
    recipe.presets.motor.roles, null, "motor", undefined, true,
    { linked: new Set(["pd_router"]), pdRouter: "motor" });
  assert.deepEqual(values(result.router.argv, "--dispatch-mode"), ["cdp"]);
  assert.deepEqual(values(result.router.argv, "--host"), ["$ROUTER_HOST"]);
});

test("Mooncake (Ascend) accepts the Motor coordinator", () => {
  const connector = strategies.pd_cluster.connectors.mooncake_ascend;
  assert.equal(pdConnectorUnavailableReason(connector, taxonomy.hardware_profiles.ascend_950dt, "motor"), null);
  assert.equal(pdInstanceTransfer({ prefill: { instances: [{}] } }, "motor").router, "motor");
});

test("legacy connector hints and point validation do not change", () => {
  const connectors = strategies.pd_cluster.connectors;
  const reason = pdConnectorUnavailableReason(connectors.mooncake_ascend, taxonomy.hardware_profiles.ascend_950dt);
  assert.equal(reason, "Mooncake (Ascend) works behind Ascend Router only.");
  const preset = {
    hardware: "gb300", strategy: "pd_cluster", select: { pd_router: "dynamo" },
    points: { custom: { label: "Custom", select: { pd_connector: "mooncake" } } },
  };
  assert.deepEqual(validatePresets({ presets: { legacy: preset } }, taxonomy, ["pd_cluster"], [], connectors), []);
});

test("the strategy embedded in a non-target PD recipe does not advertise Motor", () => {
  const recipe = fixture({
    prefill: { nodes: 1, parallelism: "tp", tp: 8 },
    decode: { nodes: 1, parallelism: "tp", tp: 8 },
  }, { pd_router: "ascend" });
  recipe.hf_id = "test/Other";
  recipe.compatible_strategies = ["pd_cluster"];
  recipe.presets.motor.default = true;
  const { recommended } = buildVariantRendering(recipe, "default", "ascend_950dt", strategies, taxonomy);
  assert.equal(recommended.pd_router, "ascend");
  assert.equal(recommended.strategy_spec.motor, undefined);
  assert.deepEqual(recommended.strategy_spec.connectors.mooncake_ascend.routers, ["ascend"]);
  assert.ok(strategies.pd_cluster.motor);
});

function pdQuery(key, preset) {
  const query = new URLSearchParams(presetLinkQuery(key, preset));
  query.set("strategy", "pd_cluster");
  query.set("nodes", "2");
  return query;
}

test("an Ascend preset without a variant restriction opens on the default variant", () => {
  const recipe = fixture({
    prefill: { nodes: 1, parallelism: "tp", tp: 8 },
    decode: { nodes: 1, parallelism: "tp", tp: 8 },
  }, { pd_router: "ascend" });
  const query = pdQuery("motor", recipe.presets.motor);
  assert.equal(query.has("variant"), false);
  assert.equal(resolveSelection(recipe, query, strategies, taxonomy).rendering.pd_router, "ascend");
});

test("a missing router selection preserves the required transfer router", () => {
  const hw = taxonomy.hardware_profiles.ascend_950dt;
  const transfer = { router: "ascend" };
  assert.deepEqual(pdLayoutRouters({}, hw, "ascend_950dt", undefined, transfer, true), ["ascend"]);
  assert.deepEqual(pdLayoutRouters({}, hw, "ascend_950dt", {}, transfer, true), ["ascend"]);
});

test("only the eight tutorial models offer Motor, preserving Ascend defaults and worker commands", () => {
  const models = new Set([
    "deepseek-ai/DeepSeek-V4.1-Flash", "moonshotai/Kimi-K3.1-Pro", "zai-org/GLM-5.2",
    "zai-org/GLM-5.3-Flash", "Qwen/Qwen3.5-397B-A17B", "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B", "stepfun-ai/Step-5-Preview",
  ]);
  assert.deepEqual(new Set(strategies.pd_cluster.motor.models), models);
  // These guides ship independently in vllm-ascend and can postdate the source lock.
  const guideOnly = new Set(["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.8-27B", "stepfun-ai/Step-5-Preview"]);
  for (const recipe of getAllRecipes()) {
    const enabled = models.delete(recipe.hf_id);
    let checked = false;
    for (const [key, preset] of Object.entries(recipe.presets || {})) {
      if (preset.select?.pd_router !== "ascend" || preset.pd_launch) continue;
      const query = pdQuery(key, preset);
      const read = () => resolveSelection(recipe, query, strategies, taxonomy).rendering;
      const original = read();
      query.set("pd_router", "motor");
      const result = read();
      if (!enabled) {
        assert.notEqual(result?.pd_router, "motor", recipe.hf_id);
        continue;
      }
      checked = true;
      assert.equal(original.pd_router, "ascend", key);
      assert.match(original.router.command, /load_balance_proxy_server_example\.py/);
      assert.equal(result.pd_router, "motor", key);
      assert.equal(result.pd_connector, "mooncake_ascend");
      assert.match(result.router.command, /^python3 -m coord /);
      assert.deepEqual(result.prefill, original.prefill);
      assert.deepEqual(result.decode, original.decode);
      query.set("pd_router", "ascend");
      assert.deepEqual(read().router, original.router);
    }
    if (enabled && !guideOnly.has(recipe.hf_id)) assert.ok(checked, recipe.hf_id);
    if (!enabled) assert.doesNotMatch(recipe.guide || "", /python3 -m coord /, recipe.hf_id);
  }
  assert.deepEqual([...models], []);
});
