import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { resolveCommand } from "../src/lib/command-synthesis.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { buildVariantRendering, resolveSelection } from "../src/lib/recipe-render.js";
import { presetLinkQuery } from "../src/lib/selection-params.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { ascendPdRecipe, sharedAscendPdRecipe } from "./fixtures/ascend-pd.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();
const values = (argv, flag) => argv.filter((_, i) => argv[i - 1] === flag);

function read(recipe, params = {}) {
  const query = new URLSearchParams(presetLinkQuery("ascend_pd", recipe.presets.ascend_pd));
  for (const [key, value] of Object.entries(params)) query.set(key, value);
  return resolveSelection(recipe, query, strategies, taxonomy);
}

test("switching the router preserves the workers, ports and instance boundaries", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.router_port = 19080;
  Object.assign(preset.roles.prefill, { nodes: 2, pp: 2, instances: [
    { engine_id: "p0" }, { engine_id: "p1", args: ["--port", "8100"] },
  ] });
  preset.roles.decode.nodes = 2;
  const original = read(recipe).rendering;
  preset.supported_pd_routers = ["motor", "ascend"];
  assert.equal(read(recipe).rendering.pd_router, "ascend");
  const resolved = read(recipe, { pd_router: "motor" });
  const r = resolved.rendering;
  assert.deepEqual(resolved.selection.adjusted, []);
  assert.deepEqual(r.supported_pd_routers, ["ascend", "motor"]);
  assert.equal(r.pd_router, "motor");
  assert.equal(r.pd_connector, "mooncake_ascend");
  assert.deepEqual(r.prefill, original.prefill);
  assert.deepEqual(r.decode, original.decode);
  assert.equal(r.router.port, 19080);
  assert.deepEqual(values(r.router.argv, "--dispatch-mode"), ["cpcd"]);
  assert.deepEqual(values(r.router.argv, "--prefill"), ["$PREFILL_NODE_1:8001", "$PREFILL_NODE_3:8100"]);
  assert.deepEqual(values(r.router.argv, "--decode"), ["$DECODE_NODE_1:8002,8003;$DECODE_NODE_2:8002,8003"]);
  assert.ok(r.router.command.includes('--decode "$DECODE_NODE_1:8002,8003;$DECODE_NODE_2:8002,8003"'));
  assert.ok(r.router.dockerCommand.includes("--entrypoint python3 example/ascend:fixture -m coord"));
  assert.equal(r.router.install, undefined);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(md.includes(r.router.command));
  assert.ok(md.includes("MindIE Motor Coordinator"));
  assert.deepEqual(read(recipe, { pd_router: "ascend" }).rendering.router, original.router);
});

test("the active preset and point determine the router default and the allowed choices", () => {
  const recipe = ascendPdRecipe();
  const p = recipe.presets.ascend_pd;
  recipe.presets.other = structuredClone(p);
  p.supported_pd_routers = ["ascend", "motor"];
  p.points = { tuned: { label: "Tuned", select: { pd_router: "motor" } } };
  assert.equal(read(recipe, { point: "tuned" }).rendering.pd_router, "motor");
  assert.equal(read(recipe, { point: "tuned", pd_router: "ascend" }).rendering.pd_router, "ascend");
  const stale = read(recipe, { preset: "other", pd_router: "motor", pd_connector: "nixl" });
  assert.equal(stale.rendering.pd_router, "ascend");
  assert.equal(stale.rendering.pd_connector, "mooncake_ascend");
  assert.equal(stale.rendering.supported_pd_routers, undefined);
  assert.deepEqual(stale.selection.adjusted.map((a) => a.param), ["pd_router", "pd_connector"]);
  const baseline = read(recipe, { preset: "baseline", pd_router: "motor" });
  assert.equal(baseline.rendering.pd_router, "vllm");
  assert.ok(baseline.selection.adjusted.some((a) => a.param === "pd_router"));
});

test("direct CPCD uses the configured bind and timeout without requiring a config file", () => {
  const recipe = ascendPdRecipe(), p = recipe.presets.ascend_pd;
  const original = read(recipe).rendering;
  p.supported_pd_routers = ["ascend", "motor"];
  p.coordinator = { bind: "127.0.0.1", startup_timeout: 1800 };
  const motor = () => read(recipe, { pd_router: "motor" }).rendering;
  const r = motor();
  assert.deepEqual(values(r.router.argv, "--host"), ["127.0.0.1"]);
  assert.deepEqual(values(r.router.argv, "--startup-timeout"), ["1800"]);
  assert.doesNotMatch(r.router.command, /--config|coord-ports/);
  assert.doesNotMatch(r.router.dockerCommand, /--volume/);
  assert.deepEqual(r.prefill, original.prefill);
  assert.deepEqual(r.decode, original.decode);
  assert.deepEqual(read(recipe).rendering.router, original.router);
  p.coordinator.bind = "${PREFILL_NODE_1}";
  assert.deepEqual(values(motor().router.argv, "--host"), ["$PREFILL_NODE_1"]);
  p.coordinator.bind = "$ROUTER_HOST";
  assert.deepEqual(values(motor().router.argv, "--host"), ["$ROUTER_HOST"]);
  p.coordinator = { bind: "$PREFILL_NODE_1", config: { inference_workers_config: { worker_metaserver_base_port: 0 } } };
  assert.ok(motor().router.command.includes('"worker_metaserver_base_port": 0'));
  p.coordinator.config.api_config = { coordinator_obs_port: 8001 };
  assert.throws(() => resolveCommand(recipe, "default", "pd_cluster", p.hardware, [], strategies, taxonomy,
    [], 2, null, {}, null, null, "python", "motor", "http", null, "ascend_pd", null, "mooncake_ascend"), /worker port/);
});

test("native and Docker launchers prepare the same Coordinator JSON before startup", (t) => {
  const recipe = sharedAscendPdRecipe("ascend_950dt"), p = recipe.presets.ascend_pd;
  p.select.pd_router = "motor";
  const config = { api_config: { coordinator_obs_port: 18082 } };
  p.coordinator = { bind: "$PD_WORKER_HOST", config };
  const resolved = read(recipe);
  const { router } = resolved.rendering;
  assert.deepEqual(router.config, config);
  assert.deepEqual(values(router.argv, "--config"), ["./coord-ports.json"]);
  assert.deepEqual(values(router.argv, "--startup-timeout"), []);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  assert.ok(selectionMarkdown(recipe, resolved, { taxonomy, strategies, urls: { page, json: page + ".json" } }).includes(router.command));
  const shell = process.platform === "win32" ? join(process.env.ProgramFiles || "C:/Program Files", "Git/bin/bash.exe") : "/bin/sh";
  if (!existsSync(shell)) return t.skip("POSIX shell required");
  const cwd = mkdtempSync(join(tmpdir(), "motor config "));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const run = (tool, command) => {
    const script = `${tool}() { test -s ./coord-ports.json && printf '%s\\0' "$@"; }
PD_WORKER_HOST=192.0.2.1
ROUTER_PORT=18085
${command}`;
    const args = execFileSync(shell, ["-c", script], { cwd, encoding: "utf8" }).split("\0").slice(0, -1);
    const file = join(cwd, "coord-ports.json");
    assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), config);
    rmSync(file);
    return args;
  };
  const native = run("python3", router.command);
  assert.deepEqual(values(native, "--host"), ["192.0.2.1"]);
  assert.deepEqual(values(native, "--config"), ["./coord-ports.json"]);
  const docker = run("docker", router.dockerCommand);
  assert.match(values(docker, "--volume")[0], /motor config .*\/coord-ports\.json:\/etc\/coord-ports\.json:ro$/);
  assert.deepEqual(docker.slice(docker.indexOf("-m")), native.map((arg) => arg === "./coord-ports.json" ? "/etc/coord-ports.json" : arg));
});

test("a Coordinator-only shared-host preset uses internal DP HTTP listeners and a reachable CDP host", () => {
  const recipe = sharedAscendPdRecipe("ascend_950dt");
  const p = recipe.presets.ascend_pd;
  p.select.pd_router = "motor";
  for (const role of Object.values(p.roles)) {
    role.json_args["--kv-transfer-config"] = { kv_connector_extra_config: { use_layerwise: true } };
  }
  const { rendering: r, selection } = read(recipe, { pd_router: "ascend", pd_connector: "nixl" });
  assert.equal(r.pd_router, "motor");
  assert.equal(r.pd_connector, "mooncake_ascend");
  assert.deepEqual(r.supported_pd_routers, ["motor"]);
  assert.deepEqual(selection.adjusted.map((a) => a.param), ["pd_router", "pd_connector"]);
  assert.deepEqual(values(r.router.argv, "--host"), ["$ROUTER_HOST"]);
  assert.deepEqual(values(r.router.argv, "--dispatch-mode"), ["cdp"]);
  assert.deepEqual(values(r.router.argv, "--prefill"), ["$PD_WORKER_HOST:8088"]);
  assert.deepEqual(values(r.router.argv, "--decode"), ["$PD_WORKER_HOST:8092"]);
  const page = "https://recipes.vllm.ai/test/Ascend-PD";
  const md = selectionMarkdown(recipe, read(recipe), { strategies, taxonomy, urls: { page, json: page + ".json" } });
  assert.ok(md.includes('export ROUTER_PORT="${ROUTER_PORT:-30000}"'));
  assert.match(md, /IPv4 address reachable from Decode/);
  p.coordinator = { bind: "192.0.2.21", config: { inference_workers_config: { worker_metaserver_base_port: 18090 } } };
  assert.deepEqual(values(read(recipe).rendering.router.argv, "--host"), ["192.0.2.21"]);
  const bound = selectionMarkdown(recipe, read(recipe), { taxonomy, strategies, urls: { page, json: page + ".json" } });
  assert.doesNotMatch(bound, /Set `ROUTER_HOST`/);
  const direct = () => resolveCommand(recipe, "default", "pd_cluster", p.hardware, [], strategies, taxonomy,
    [], 2, null, {}, null, null, "python", "motor", "http", null, "ascend_pd", null, "mooncake_ascend");
  p.coordinator.config.inference_workers_config.worker_metaserver_base_port = 0;
  assert.throws(direct, /nonzero.*CDP/);
  p.coordinator = { bind: "0.0.0.0" };
  assert.throws(direct, /reachable/);
  delete p.coordinator;
  for (const role of Object.values(p.roles)) {
    role.json_args["--kv-transfer-config"] = { kv_connector: "MooncakeLayerwiseConnector" };
  }
  assert.deepEqual(values(read(recipe).rendering.router.argv, "--dispatch-mode"), ["cdp"]);
});

test("a Motor declaration cannot enable Coordinator on non-Huawei hardware", () => {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.supported_pd_routers = ["ascend", "motor"];
  for (const hardware of ["h200", "mi300x"]) {
    recipe.meta.hardware = { [hardware]: "supported" };
    recipe.variants.default.supported_hardware = [hardware];
    preset.hardware = hardware;
    const r = resolveCommand(recipe, "default", "pd_cluster", hardware, [], strategies, taxonomy,
      [], 2, null, {}, null, null, "python", "motor", "http", null, "ascend_pd", null, "mooncake_ascend");
    assert.equal(r.pdRouter, "vllm");
    assert.ok(r.routerUnavailableReason);
    assert.notEqual(r.kvConnector.selected, "mooncake_ascend");
    assert.doesNotMatch(r.router.command, /-m coord/);
  }
});

test("a default Coordinator preset is scoped to its recommendation and keeps Ascend PCP workers", () => {
  const recipe = ascendPdRecipe();
  recipe.compatible_strategies = ["pd_cluster"];
  const p = recipe.presets.ascend_pd;
  p.default = true;
  p.roles = { prefill: { nodes: 1, parallelism: "dep", tp: 1, pcp: 4 }, decode: { nodes: 1, parallelism: "dep", tp: 1 } };
  const recommended = () => buildVariantRendering(recipe, "default", p.hardware, strategies, taxonomy).recommended;
  const proxy = recommended();
  assert.equal(proxy.strategy_spec.motor, undefined);
  p.select.pd_router = "motor";
  const coord = recommended();
  assert.equal(coord.pd_router, "motor");
  assert.equal(coord.strategy_spec.motor.display_name, coord.router.label);
  assert.deepEqual(coord.prefill, proxy.prefill);
  assert.deepEqual(coord.decode, proxy.decode);
  assert.deepEqual(values(coord.router.argv, "--prefill"), ["$PREFILL_NODE_1:8001"]);
  recipe.compatible_strategies.push("multi_node_dep");
  const dep = read(recipe).rendering;
  assert.equal(dep.prefill.dpSize, 2);
  assert.deepEqual(values(dep.router.argv, "--prefill"), ["$PREFILL_NODE_1:8001,8002"]);
});
