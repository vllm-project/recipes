import assert from "node:assert/strict";
import { test } from "node:test";
import { validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { poolStageTabs } from "../src/lib/pool-stage-view.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { validatePresets } from "../src/lib/recipe-presets.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const values = (argv, flag) => argv.filter((_, i) => argv[i - 1] === flag);

function resolve(recipe, router, poolInputs) {
  const query = new URLSearchParams({ hardware: recipe.presets.pd.hardware, preset: "pd" });
  if (router) query.set("pd_router", router);
  return resolveSelection(recipe, query, strategies, taxonomy, { poolInputs });
}

test("fixed PD keeps the proxy stage and all worker commands when switching to Motor", () => {
  const recipe = poolRecipe(), preset = recipe.presets.pd;
  preset.pd_launch.proxy.args = ["--workers", "4", "--max-retries", "1"];
  const original = resolve(recipe).rendering;
  assert.equal(original.pd_router, "ascend");
  assert.deepEqual(resolve(recipe, "motor").rendering, original);
  preset.supported_pd_routers = ["ascend", "motor"];
  const resolved = resolve(recipe, "motor");
  const { rendering: result, selection } = resolved;
  assert.equal(selection.pd_router, "motor");
  assert.equal(result.pd_router, "motor");
  assert.equal(result.pd_connector, "mooncake_ascend");
  for (const key of ["pd_launch", "prefill", "decode", "clients"]) assert.deepEqual(result[key], original[key]);
  assert.deepEqual(result.router.argv.slice(0, 3), ["python3", "-m", "coord"]);
  assert.deepEqual(values(result.router.argv, "--port"), ["9000"]);
  assert.deepEqual(values(result.router.argv, "--prefill"), ["$HOST_PD0:8000"]);
  assert.deepEqual(values(result.router.argv, "--decode"), ["$HOST_PD0:8001"]);
  assert.doesNotMatch(result.router.command, /--workers|--max-retries|proxy_server/);
  const tab = poolStageTabs(result.pd_launch, result).at(-1);
  assert.equal(tab.role, "proxy");
  assert.equal(tab.label, strategies.pd_cluster.motor.display_name);
  assert.equal(tab.command, result.router.command);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(recipe, resolved, { taxonomy, strategies, urls: { page, json: page + ".json" } });
  assert.ok(md.includes(tab.command));
  assert.deepEqual(resolve(recipe, "ascend").rendering.router, original.router);
});

test("a Motor-only PD launch exposes one group per role across hosts and skips headless workers", () => {
  const recipe = poolRecipe(), preset = recipe.presets.pd;
  preset.select.pd_router = "motor";
  preset.select.kv_offload = "ascend_store_mooncake";
  preset.env = { MOONCAKE_CONFIG_PATH: "/etc/mooncake.json" };
  preset.pd_launch = { hosts: ["p0", "p1", "d0", "d1"], proxy: { host: "p0", bind: "$HOST_P0" } };
  const { prefill, decode } = preset.roles;
  prefill.pp = 2;
  prefill.processes = ["p0", "p1"].map((host, rank) => ({
    id: host, host, devices: [0], group: "pp", node_rank: rank, dp_start: 0, local_dp: 1,
    ...(rank ? { headless: true } : { http_port: 8100 }),
  }));
  decode.parallelism = "dep";
  decode.rank_arg = "start_rank";
  decode.processes = ["d1", "d0"].map((host, i) => ({
    id: host, host, devices: [0, 1], dp_start: 2 * (1 - i), local_dp: 2, http_port: 8200, http_ports: [8200, 8201],
  }));
  assert.deepEqual(validatePresets(recipe, taxonomy, recipe.compatible_strategies, [], strategies.pd_cluster.connectors), []);
  const inputs = { "hosts.p0.address": "192.0.2.1", "hosts.d0.address": "192.0.2.2", "hosts.d1.address": "192.0.2.3" };
  const result = resolve(recipe, undefined, inputs).rendering;
  assert.equal(result.pd_router, "motor");
  assert.deepEqual(values(result.router.argv, "--host"), ["192.0.2.1"]);
  assert.deepEqual(values(result.router.argv, "--prefill"), ["192.0.2.1:8100"]);
  assert.deepEqual(values(result.router.argv, "--decode"), ["192.0.2.2:8200,8201;192.0.2.3:8200,8201"]);
  assert.equal(result.decode.node_commands[0].host, "d1");
  assert.equal(resolve(recipe, "ascend").rendering.pd_router, "motor");
});

test("pooled Motor dispatch follows the live transfer protocol, independent of the Store", () => {
  const recipe = poolRecipe(), preset = recipe.presets.pd;
  preset.supported_pd_routers = ["ascend", "motor"];
  const setTransfer = (push) => {
    for (const role of Object.values(preset.roles)) {
      const { kv_role } = JSON.parse(role.args[1]);
      role.args = ["--kv-transfer-config", JSON.stringify({
        kv_connector: "MultiConnector", kv_role, kv_connector_extra_config: { connectors: [
          { kv_connector: "AscendStoreConnector", kv_role, kv_connector_extra_config: { backend: "memcache", use_layerwise: true } },
          { kv_connector: "MooncakeConnectorV2", kv_role, kv_connector_extra_config: { use_layerwise: push } },
        ] },
      })];
    }
  };
  setTransfer(false);
  const pull = resolve(recipe, "motor").rendering;
  assert.deepEqual(values(pull.router.argv, "--dispatch-mode"), ["cpcd"]);
  setTransfer(true);
  const push = resolve(recipe, "motor").rendering;
  assert.deepEqual(values(push.router.argv, "--dispatch-mode"), ["cdp"]);
  assert.deepEqual(values(push.router.argv, "--host"), ["$HOST_PD0"]);
  assert.equal(push.clients.host, "$HOST_PD0");
  assert.equal(preset.pd_launch.proxy.bind, undefined);
  Object.assign(preset.pd_launch.proxy, { mode: "layerwise", bind: "${HOST_PD0}" });
  const direct = (ip) => resolveCommand(recipe, "default", preset.strategy, preset.hardware, [], strategies, taxonomy,
    [], 1, null, {}, preset.select.kv_offload, null, "python", "motor", "http", null, "pd", null,
    preset.select.pd_connector, { "hosts.pd0.address": ip });
  assert.deepEqual(values(direct("192.0.2.1").router.argv, "--host"), ["192.0.2.1"]);
  assert.throws(() => direct("0.0.0.0"), /reachable/);
  assert.throws(() => direct("host.example.org"), /IPv4/);
  preset.pd_launch.proxy.bind = "192.0.2.1";
  assert.throws(() => direct("host.example.org"), /IPv4.*HOST_PD0/);
  preset.pd_launch.proxy.bind = "host.example.org";
  assert.throws(() => validateAscendPoolLaunch(preset, taxonomy.hardware_profiles[preset.hardware]), /IPv4/);
});
