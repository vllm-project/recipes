import assert from "node:assert/strict";
import { test } from "node:test";
import Ajv from "ajv";
import { poolContainerCommand } from "../src/lib/ascend-pool-launch.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { validatePoolPreset } from "../src/lib/recipe-presets.js";
import { copySelectionMarkdown, selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { poolConfigView } from "../src/lib/pool-stage-view.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { memcachePdPreset, poolRecipe } from "./fixtures/ascend-pool.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();

function resolve(preset, poolInputs, point) {
  const recipe = poolRecipe();
  recipe.presets = { pool: preset };
  const query = new URLSearchParams({ preset: "pool", hardware: preset.hardware });
  if (point) query.set("point", point);
  const resolved = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs });
  assert.equal(resolved.selection.preset, "pool");
  const urls = selectionUrls("https://recipes.example", recipe.hf_id, query, preset.hardware);
  return { recipe, resolved, options: { strategies, taxonomy, urls } };
}

// Qwen3.8-Flash-Next A2: each host uses the same filename on its own mount and device.
function qwenA2() {
  const preset = memcachePdPreset(true);
  preset.hardware = "ascend_910b";
  preset.roles.prefill.processes[0].host = "p";
  preset.roles.decode.processes[0].host = "d";
  Object.assign(preset.pd_launch, {
    hosts: ["p", "d"], proxy: { host: "p" },
    stages: [{ start: ["p", "d"], wait: "http_ready" }, { start: ["proxy"] }],
    container: { volumes: ["${MEMCACHE_CONFIG_DIR}:${MEMCACHE_CONFIG_DIR}"], devices: ["${SSD_DEVICE_PATH}:${SSD_DEVICE_PATH}"] },
    pool_config: [
      { id: "meta", roles: ["prefill"], path: "${MEMCACHE_CONFIG_DIR}/mmc-meta.conf", memcache_template: "mmc-meta.conf",
        text: "ock.mmc.meta_service_url = tcp://${HOST_P}:5000" },
      { id: "local", path: "${MEMCACHE_CONFIG_DIR}/mmc-local.conf", memcache_template: "mmc-local.conf",
        text: "ock.mmc.meta_service_url = tcp://${HOST_P}:5000\nubsio.disk.path = ${SSD_DEVICE_PATH}\nubsio.standalone.force_new_disk = true" },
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
  preset.roles.prefill.processes[0].host = "p";
  const decode = preset.roles.decode;
  decode.parallelism = "dep";
  decode.rank_arg = "rank";
  const [first] = decode.processes;
  Object.assign(first, { host: "d1", id: "d1" });
  decode.processes.push({ ...first, host: "d2", id: "d2", dp_start: 1 });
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
  assert.deepEqual(await Response.json(resolved.rendering.pd_launch).json(), resolved.rendering.pd_launch);
  const markdown = selectionMarkdown(recipe, resolved, options);
  assert.equal(await copySelectionMarkdown(recipe, resolved, options), markdown);
  for (const step of resolved.rendering.pd_launch.steps.config) {
    const heading = "### Pool config: " + step.label + " on " + step.host + "\n";
    const section = markdown.split(heading)[1]?.split("\n### ")[0];
    const view = poolConfigView(step);
    assert.equal(view.text, step.file_content ?? step.command);
    assert.ok(section?.includes(view.description), heading);
    if (step.warning) {
      assert.ok(section.includes(step.warning), heading);
      assert.ok(section.indexOf(step.warning) < section.indexOf(view.text), heading);
    }
    assert.ok(section.includes("```" + view.language + "\n" + view.text + "\n```"), heading);
    if (step.memcache_template) {
      assert.match(view.description, /Overrides only/);
      assert.ok(view.description.includes(step.memcache_template));
      assert.ok(section.includes(step.command));
    } else if (step.file_content != null) {
      assert.doesNotMatch(section, /python3|<<'PY'|set -eu/);
    } else {
      assert.equal(view.language, "bash");
      assert.equal(view.helper, undefined);
    }
  }
}

test("host-specific config files pass schema validation for presets and points and respect role membership", () => {
  const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  const preset = qwenA2();
  const meta = preset.pd_launch.pool_config[0];
  meta.host = "p";
  preset.points = { custom: { label: "Custom", pd_launch: { pool_config: structuredClone(preset.pd_launch.pool_config) } } };
  assert.ok(schema({ pool: preset }), JSON.stringify(schema.errors));
  preset.points.custom.pd_launch.pool_config[0].host = "bad host";
  assert.equal(schema({ pool: preset }), false);
  delete preset.points;
  const validate = () => validatePoolPreset(preset, taxonomy.hardware_profiles[preset.hardware]);
  meta.host = "d";
  assert.throws(validate, /host does not serve/);
  meta.host = "unknown";
  assert.throws(validate, /undeclared host/);
});

test("950DT pool containers inherit UB devices and read-only mounts exactly once", () => {
  const meta = { isNpu: true, image: "ascend", npuDeviceCount: 16, npuDeviceIds: [4, 5], ascendUb: true };
  const host = { host: "d", devices: ["/dev/ummu", "/dev/nvme0n1"], volumes: ["/usr/bin/urma_admin:/usr/bin/urma_admin:ro"] };
  const command = poolContainerCommand(host, meta);
  for (const flag of ["--device /dev/ummu", "--device /dev/uburma", "--device /dev/nvme0n1",
    "--device /dev/davinci4", "--device /dev/davinci5", "-v /usr/bin/urma_admin:/usr/bin/urma_admin:ro",
    "-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro"]) assert.equal(command.split(flag).length, 2, flag);
  assert.doesNotMatch(command, /davinci0/);
  assert.doesNotMatch(poolContainerCommand({}, { ...meta, ascendUb: false }), /ummu|uburma|urma_admin/);
});

test("host-specific files, helpers and workers resolve role and local host aliases identically", async (t) => {
  const preset = qwenA2();
  const path = "$MEMCACHE_CONFIG_DIR/${HOST_IP}_local.conf";
  for (const lane of Object.values(preset.roles)) lane.env.MMC_LOCAL_CONFIG_PATH = path;
  preset.pd_launch.pool_config = ["p", "d"].map((host) => ({
    id: host + "-file", host, path, memcache_template: false,
    text: "# " + host + "\nock.mmc.meta_service_url=tcp://$PREFILL_NODE_1:5000\nubsio.standalone.force_new_disk=false",
  }));
  const inputs = { pool_mode: "new", MEMCACHE_CONFIG_DIR: "/config", HOST_P: "192.0.2.1", HOST_D: "192.0.2.2" };
  const selection = resolve(preset, inputs);
  const { rendering } = selection.resolved;
  const files = rendering.pd_launch.steps.config;
  assert.equal(files.length, 2);
  for (const [index, role] of ["prefill", "decode"].entries()) {
    const file = files[index];
    assert.equal(file.path, "/config/192.0.2." + (index + 1) + "_local.conf");
    assert.equal(rendering[role].processes[0].env.MMC_LOCAL_CONFIG_PATH, file.path);
    assert.ok(file.file_content.startsWith("# " + file.host + "\n"));
    assert.ok(file.file_content.includes("tcp://192.0.2.1:5000"));
    assert.ok(file.command.includes("192.0.2.1"));
    assert.doesNotMatch(file.command, /PREFILL_NODE_1|HOST_IP/);
  }
  await verifyCopies(t, selection);
});

test("Qwen A2 binds each host's local INI to its worker, disk and container", async (t) => {
  const preset = qwenA2();
  const poolInputs = { pool_mode: "new", "hosts.p.address": "192.0.2.1",
    "hosts.p.MEMCACHE_CONFIG_DIR": "/cfg/P", "hosts.p.SSD_DEVICE_PATH": "/dev/ssdP",
    "hosts.d.MEMCACHE_CONFIG_DIR": "/cfg/D", "hosts.d.SSD_DEVICE_PATH": "/dev/ssdD" };
  const selection = resolve(preset, poolInputs);
  const { rendering } = selection.resolved;
  const { steps } = rendering.pd_launch;
  assert.deepEqual(steps.config.map(({ id, host }) => [id, host]), [["meta", "p"], ["local", "p"], ["local", "d"]]);
  assert.equal(steps.config[0].warning, undefined);
  for (const [host, role] of [["p", "prefill"], ["d", "decode"]]) {
    const config = steps.config.find((step) => step.id === "local" && step.host === host);
    const disk = poolInputs["hosts." + host + ".SSD_DEVICE_PATH"];
    const dir = poolInputs["hosts." + host + ".MEMCACHE_CONFIG_DIR"];
    assert.equal(config.path, dir + "/mmc-local.conf");
    assert.equal(config.format, "ini");
    assert.equal(config.memcache_template, "mmc-local.conf");
    assert.ok(config.file_content.includes("ubsio.disk.path = " + disk));
    assert.match(config.file_content, /^ubsio\.standalone\.force_new_disk = true$/m);
    assert.match(config.warning, /WARNING.*force_new_disk/);
    assert.match(config.warning, /restart without clearing.*ubsio\.standalone\.force_new_disk=false.*Use existing pool/);
    assert.ok(rendering[role].command.includes("# " + config.warning));
    assert.doesNotMatch(config.file_content, /WARNING|Use existing pool/);
    assert.equal(rendering[role].processes[0].env.MMC_LOCAL_CONFIG_PATH, config.path);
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
    const [worker] = rendering[config.id].node_commands.find((node) => node.host === config.host).processes;
    assert.equal(config.path, "/mount/" + config.host + "/mooncake.json");
    assert.equal(worker.env.MOONCAKE_CONFIG_PATH, config.path);
    assert.ok(config.command.includes("cat > " + config.path + " <<'JSON'"));
    assert.equal(config.format, "json");
    assert.equal(config.warning, undefined);
    assert.deepEqual(JSON.parse(config.file_content), { master_server_address: "192.0.2.100:50088", preferred_segment: config.id === "decode" });
    assert.match(config.command, /"master_server_address": "192\.0\.2\.100:50088"/);
    assert.ok(config.command.includes('"preferred_segment": ' + (config.id === "decode")));
  }
  await verifyCopies(t, selection);
});

test("operating points select the same provider storage in the Builder rendering, Copy, JSON and Markdown", async (t) => {
  const preset = qwenA2();
  const layout = preset.pd_launch;
  const { devices } = layout.container;
  delete layout.container.devices;
  layout.memcache_storage = "dram";
  const client = { ...layout.pool_config[1], memcache_template: false,
    text: "ock.mmc.local_service.protocol=device_sdma\nock.mmc.local_service.dram.size=0GB" };
  const provider = { ...client, id: "provider", path: "$MEMCACHE_CONFIG_DIR/mmc-local-standalone.conf",
    text: client.text.replace("0GB", "200GB") };
  layout.pool_config = [client, provider];
  const services = ["p", "d"].map((host) => ({ id: "provider-" + host, host, command: "start-provider",
    ready_when: "Wait for Successful initialization on " + host, memcache_config: "provider", memcache_storage: "dram" }));
  layout.pool_service = services;
  preset.points = { dram: { label: "DRAM", default: true },
    ssd: { label: "DRAM + SSD", pd_launch: { container: { devices }, pool_config: [client,
      { ...provider, text: provider.text + "\nubsio.disk.path=$SSD_DEVICE_PATH\nubsio.standalone.force_new_disk=true" }],
      pool_service: services.map((service) => ({ ...service, memcache_storage: "ssd" })) } } };
  const poolInputs = { pool_mode: "new", "hosts.p.MEMCACHE_CONFIG_DIR": "/cfg/p", "hosts.d.MEMCACHE_CONFIG_DIR": "/cfg/d",
    "hosts.p.SSD_DEVICE_PATH": "/dev/ssd-p", "hosts.d.SSD_DEVICE_PATH": "/dev/ssd-d" };
  const dramSelection = resolve(preset, poolInputs);
  const dram = dramSelection.resolved.rendering.pd_launch;
  assert.equal(dram.pool_mode, "new");
  await verifyCopies(t, dramSelection);
  await verifyCopies(t, resolve(preset, { ...poolInputs, pool_mode: "existing" }));
  const dramMarkdown = selectionMarkdown(dramSelection.recipe, dramSelection.resolved, dramSelection.options);
  assert.deepEqual(dram.preflight.map((check) => check.host), ["p", "d"]);
  for (const step of dram.steps.config) {
    assert.equal(step.format, "ini");
    assert.equal(step.warning, undefined);
    assert.equal(step.file_content, step.id === "provider" ? provider.text : client.text);
    assert.doesNotMatch(step.command, /MEMCACHE_TEMPLATE_DIR|find_spec/);
  }
  for (const role of ["prefill", "decode"]) {
    const [worker] = dramSelection.resolved.rendering[role].processes;
    assert.equal(worker.env.MMC_LOCAL_CONFIG_PATH, "/cfg/" + worker.host + "/mmc-local.conf");
    assert.doesNotMatch(worker.command, /python3|mmc-local-standalone/);
    assert.match(worker.command, /< "\$MMC_LOCAL_CONFIG_PATH"/);
    assert.ok(dramMarkdown.includes(worker.command));
  }
  for (const host of dram.steps.container.hosts) assert.doesNotMatch(host.command, /ssd-[pd]/);
  for (const service of dram.steps.service) {
    assert.match(service.command, /storage.enabled/);
    assert.doesNotMatch(service.command, /unsupported DRAM-only LocalService setting|protocols =|settings =/);
    assert.ok(dramMarkdown.includes(service.command));
  }
  const selection = resolve(preset, poolInputs, "ssd");
  const { steps } = selection.resolved.rendering.pd_launch;
  await verifyCopies(t, selection);
  const markdown = selectionMarkdown(selection.recipe, selection.resolved, selection.options);
  for (const service of steps.service) {
    const host = service.host;
    assert.ok(steps.container.hosts.find((step) => step.host === host).command.includes("--device /dev/ssd-" + host));
    const config = steps.config.find((step) => step.host === host && step.id === "provider");
    assert.ok(config.command.includes("/dev/ssd-" + host));
    assert.match(config.file_content, /^ubsio\.standalone\.force_new_disk=true$/m);
    assert.match(config.warning, /WARNING.*force_new_disk/);
    assert.equal(steps.config.find((step) => step.host === host && step.id === "local").warning, undefined);
    assert.match(service.command, /# WARNING/);
    assert.ok(service.command.includes("/cfg/" + host + "/mmc-local-standalone.conf"));
    assert.doesNotMatch(service.command, /requires exactly one explicit/);
    assert.ok(markdown.includes(service.description));
    assert.ok(markdown.includes(service.command));
  }
});
