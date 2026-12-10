import assert from "node:assert/strict";
import { test } from "node:test";
import { copySelectionMarkdown, selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { memcachePdPreset, poolRecipe } from "./fixtures/ascend-pool.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();

function resolve(preset, poolInputs) {
  const recipe = poolRecipe();
  recipe.presets = { pool: preset };
  const query = new URLSearchParams({ preset: "pool", hardware: preset.hardware });
  const resolved = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs });
  assert.equal(resolved.selection.preset, "pool");
  const urls = selectionUrls("https://recipes.example", recipe.hf_id, query, preset.hardware);
  return { recipe, resolved, options: { strategies, taxonomy, urls } };
}

// Qwen3.8-Flash-Next A2: each host uses the same filename on its own mount and device.
function qwenA2() {
  const preset = memcachePdPreset(true);
  preset.hardware = "ascend_910b";
  preset.roles.prefill.instances[0].host = "p";
  preset.roles.decode.instances[0].host = "d";
  Object.assign(preset.pd_launch, {
    hosts: ["p", "d"], proxy: { host: "p" },
    stages: [{ start: ["p", "d"], wait: "http_ready" }, { start: ["proxy"] }],
    container: { volumes: ["${MEMCACHE_CONFIG_DIR}:${MEMCACHE_CONFIG_DIR}"], devices: ["${SSD_DEVICE_PATH}:${SSD_DEVICE_PATH}"] },
    pool_config: [
      { id: "meta", roles: ["prefill"], path: "${MEMCACHE_CONFIG_DIR}/mmc-meta.conf", memcache_template: "mmc-meta.conf",
        text: "ock.mmc.meta_service_url = tcp://${HOST_P}:5000" },
      { id: "local", path: "${MEMCACHE_CONFIG_DIR}/mmc-local.conf", memcache_template: "mmc-local.conf",
        text: "ock.mmc.meta_service_url = tcp://${HOST_P}:5000\nubsio.disk.path = ${SSD_DEVICE_PATH}\nubsio.standalone.force_new_disk = false" },
    ],
    pool_service: [{ id: "meta-service", host: "p", command: "start-meta" }],
  });
  return preset;
}

// MiniMax-M3.1-Flash 950DT: D1 and D2 share a JSON schema but have independent paths.
function minimax950DT() {
  const preset = memcachePdPreset();
  preset.select.kv_offload = "ascend_store_mooncake";
  for (const role of Object.values(preset.roles)) role.env = { MOONCAKE_CONFIG_PATH: "${MOONCAKE_CONFIG_PATH}" };
  preset.roles.prefill.instances[0].host = "p";
  const decode = preset.roles.decode;
  decode.parallelism = "dep";
  decode.rank_arg = "rank";
  const [first] = decode.instances;
  Object.assign(first, { host: "d1", id: "d1" });
  decode.instances.push({ ...first, host: "d2", id: "d2", dp_start: 1 });
  Object.assign(preset.pd_launch, {
    hosts: ["p", "d1", "d2"], proxy: { host: "p" },
    stages: [{ start: ["d1", "d2"], wait: "http_ready" }, { start: ["p"], wait: "http_ready" }, { start: ["proxy"] }],
    pool_config: ["prefill", "decode"].map((role) => ({
      id: role, roles: [role], path: "$MOONCAKE_CONFIG_PATH", default: "/etc/mooncake.json",
      content: { master_server_address: "${HOST_P}:50088", preferred_segment: role === "decode" },
    })),
  });
  return preset;
}

async function verifyCopies(t, { recipe, resolved, options }) {
  t.mock.method(globalThis, "fetch", async () => Response.json({ guide: recipe.guide }));
  const markdown = selectionMarkdown(recipe, resolved, options);
  assert.equal(await copySelectionMarkdown(recipe, resolved, options), markdown);
  for (const { host, label, command } of resolved.rendering.pd_launch.steps.config) {
    const heading = "### Pool config: " + label + " on " + host + "\n";
    const section = markdown.split(heading)[1]?.split("\n### ")[0];
    assert.ok(section?.includes("```bash\n" + command + "\n```"), heading);
  }
}

test("Qwen A2 binds each host's local INI to its worker, disk and container", async (t) => {
  const preset = qwenA2();
  const poolInputs = { pool_mode: "new", "hosts.p.address": "192.0.2.1",
    "hosts.p.MEMCACHE_CONFIG_DIR": "/cfg/P", "hosts.p.SSD_DEVICE_PATH": "/dev/ssdP",
    "hosts.d.MEMCACHE_CONFIG_DIR": "/cfg/D", "hosts.d.SSD_DEVICE_PATH": "/dev/ssdD" };
  const selection = resolve(preset, poolInputs);
  const { rendering } = selection.resolved;
  const { steps } = rendering.pd_launch;
  assert.deepEqual(steps.config.map(({ id, host }) => [id, host]), [["meta", "p"], ["local", "p"], ["local", "d"]]);
  for (const [host, role] of [["p", "prefill"], ["d", "decode"]]) {
    const config = steps.config.find((step) => step.id === "local" && step.host === host);
    const disk = poolInputs["hosts." + host + ".SSD_DEVICE_PATH"];
    const dir = poolInputs["hosts." + host + ".MEMCACHE_CONFIG_DIR"];
    assert.equal(config.path, dir + "/mmc-local.conf");
    assert.equal(rendering[role].instances[0].env.MMC_LOCAL_CONFIG_PATH, config.path);
    assert.ok(config.command.includes(config.path));
    assert.ok(config.command.includes(disk));
    assert.ok(config.command.includes("192.0.2.1"));
    assert.ok(steps.container.hosts.find((h) => h.host === host).command.includes("--device " + disk + ":" + disk));
  }
  await verifyCopies(t, selection);

  delete poolInputs["hosts.d.MEMCACHE_CONFIG_DIR"];
  delete poolInputs["hosts.d.SSD_DEVICE_PATH"];
  const partial = resolve(preset, poolInputs).resolved.rendering.pd_launch.steps.config.find((s) => s.id === "local" && s.host === "d");
  assert.equal(partial.path, "${MEMCACHE_CONFIG_DIR}/mmc-local.conf");
  assert.match(partial.command, /SSD_DEVICE_PATH:\?/);
  assert.doesNotMatch(partial.command, /\/cfg\/P|\/dev\/ssdP/);
});

test("MiniMax renders both Decode files using their own paths and shares only the Master endpoint", async (t) => {
  const preset = minimax950DT();
  const poolInputs = { "hosts.p.address": "192.0.2.100" };
  for (const host of preset.pd_launch.hosts) poolInputs["hosts." + host + ".MOONCAKE_CONFIG_PATH"] = "/mount/" + host + "/mooncake.json";
  const selection = resolve(preset, poolInputs);
  const { rendering } = selection.resolved;
  const configs = rendering.pd_launch.steps.config;
  assert.deepEqual(configs.map((s) => [s.id, s.host]), [["prefill", "p"], ["decode", "d1"], ["decode", "d2"]]);
  for (const config of configs) {
    const [worker] = rendering[config.id].node_commands.find((node) => node.host === config.host).instances;
    assert.equal(config.path, "/mount/" + config.host + "/mooncake.json");
    assert.equal(worker.env.MOONCAKE_CONFIG_PATH, config.path);
    assert.ok(config.command.includes("cat > " + config.path + " <<EOF"));
    assert.match(config.command, /"master_server_address": "192\.0\.2\.100:50088"/);
    assert.ok(config.command.includes('"preferred_segment": ' + (config.id === "decode")));
  }
  await verifyCopies(t, selection);
});
