import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { memcachePdPreset } from "./fixtures/ascend-pool.mjs";
import { renderAscendPoolLaunch, validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";

const storage = "ock.mmc.local_service.storage.enabled";
const force = "ubsio.standalone.force_new_disk";

// Step-5-Preview's DRAM client omits storage.enabled. GLM5.3 explicitly sets
// it to false and uses max.dram.size instead of a per-node HCOM endpoint.
const step5 = [
  "ock.mmc.meta_service_url = tcp://192.0.2.1:5000",
  "ock.mmc.local_service.config_store_url = tcp://192.0.2.1:6000",
  "ock.mmc.log_level = info",
  "ock.mmc.local_service.world_size = 256",
  "ock.mmc.local_service.protocol = device_urma",
  "ock.mmc.local_service.dram.size = 64GB",
  "ock.mmc.local_service.hcom_url = tcp://192.0.2.2:27000",
].join("\n") + "\n";
const glm = step5.replace("device_urma", "device_rdma").replace("64GB", "40GB")
  .replace("ock.mmc.local_service.hcom_url = tcp://192.0.2.2:27000", "ock.mmc.local_service.max.dram.size = 1024GB\n" + storage + " = false");

function environment(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pool guard-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(path.join(dir, "vllm"), "#!/bin/sh\necho worker-started\n", { mode: 0o755 });
  if (process.platform === "win32") fs.writeFileSync(path.join(dir, "python3"), '#!/bin/sh\nexec python "$@"\n');
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  const run = (command, env = {}) => {
    const result = spawnSync(bash, ["-c", command], { encoding: "utf8", timeout: 10000,
      env: { ...process.env, PATH: dir + path.delimiter + process.env.PATH, ...env } });
    assert.ifError(result.error);
    return result;
  };
  return { dir: dir.replaceAll("\\", "/"), run };
}

function presetFor(mode, sharedConfig = false) {
  const preset = memcachePdPreset(sharedConfig);
  if (mode !== undefined) preset.pd_launch.memcache_storage = mode;
  return preset;
}

function render(dir, preset, inputs) {
  validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 16 });
  return renderAscendPoolLaunch({ preset, poolInputs: { MEMCACHE_CONFIG_DIR: dir, HOST_PD0: "127.0.0.1", ...inputs },
    proxy: { script: "proxy.py" }, selectedConnector: "mooncake_ascend",
    build(role) {
      const lane = preset.roles[role];
      return { argv: ["vllm", "serve", "test-model", ...lane.args], env: lane.env };
    },
  });
}

function withPoolSteps() {
  const preset = presetFor("ssd");
  preset.pd_launch.container = { host_prep: 'mkdir -p "$MEMCACHE_CONFIG_DIR"', reuse_host_prep: 'test -d "$MEMCACHE_CONFIG_DIR"' };
  preset.pd_launch.pool_config = ["p", "d"].map((id) => ({
    id, path: "$MEMCACHE_CONFIG_DIR/mmc-local-" + id + ".conf", memcache_template: "mmc-local.conf",
    text: `ock.mmc.meta_service_url = tcp://${id}:5000\n${force} = false\nubsio.disk.path = $SSD_DEVICE_PATH`,
  }));
  preset.pd_launch.pool_service = [{ id: "meta", host: "pd0", command: "start-meta-service" }];
  return preset;
}

test("P/D optional self-references inherit the host environment without requiring a value", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("ssd", true);
  fs.writeFileSync(path.join(dir, "mmc-local.conf"), force + "=false\n");
  preset.roles.prefill.env.OPTIONAL_VALUE = "$OPTIONAL_VALUE";
  preset.roles.decode.env.OPTIONAL_VALUE = "${OPTIONAL_VALUE}";
  for (const role of ["prefill", "decode"]) {
    const check = (inputs) => render(dir, preset, inputs)[role].processes[0].preflight_command +
      '\nprintf %s "${OPTIONAL_VALUE-unset}"';
    const unbound = check({});
    const literal = "site's $5";
    assert.match(unbound, /^export OPTIONAL_VALUE$/m);
    assert.equal(run("unset OPTIONAL_VALUE\n" + unbound).stdout, "unset");
    assert.equal(run(unbound, { OPTIONAL_VALUE: "inherited" }).stdout, "inherited");
    assert.equal(run(check({ "hosts.pd0.OPTIONAL_VALUE": literal }), { OPTIONAL_VALUE: "inherited" }).stdout, literal);
  }
  preset.roles.prefill.env.MMC_LOCAL_CONFIG_PATH = "$MMC_LOCAL_CONFIG_PATH";
  assert.notEqual(run("unset MMC_LOCAL_CONFIG_PATH\n" + render(dir, preset).prefill.command).status, 0);
});

test("Memcache config defaults follow each host in fresh and reused pool commands", async (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("ssd");
  const layout = preset.pd_launch;
  layout.hosts = ["p", "d"];
  layout.proxy.host = "p";
  const listener = net.createServer((socket) => socket.end());
  await new Promise((resolve) => listener.listen(0, "127.0.0.1", resolve));
  t.after(() => listener.close());
  const endpoint = "tcp://127.0.0.1:" + listener.address().port;
  const text = ["ock.mmc.meta_service_url=" + endpoint, "ock.mmc.local_service.config_store_url=" + endpoint, force + "=false"].join("\n");
  layout.pool_config = [];
  for (const [role, host] of [["prefill", "p"], ["decode", "d"]]) {
    preset.roles[role].processes[0].host = host;
    preset.roles[role].env.MMC_LOCAL_CONFIG_PATH = "$MMC_LOCAL_CONFIG_PATH";
    layout.pool_config.push({ id: host, roles: [role], path: "$MMC_LOCAL_CONFIG_PATH",
      default: dir + "/" + host + ".conf", memcache_template: false, text });
  }
  layout.pool_config.push({ id: "provider", roles: ["decode"], path: "$PROVIDER_PATH",
    default: dir + "/provider.conf", memcache_template: false, text });
  layout.pool_service = [
    { id: "meta", host: "p", command: 'printf %s "$MMC_LOCAL_CONFIG_PATH"' },
    { id: "provider-d", host: "d", memcache_config: "provider", memcache_storage: "ssd", command: 'printf %s "$MMC_LOCAL_CONFIG_PATH"' },
  ];
  const addresses = { HOST_P: "192.0.2.1", HOST_D: "192.0.2.2" };
  const fresh = render(dir, preset, { ...addresses, pool_mode: "new" });
  const freshShell = (script) => run("unset MMC_LOCAL_CONFIG_PATH PROVIDER_PATH\n" + script);
  for (const step of fresh.pdLaunch.steps.config) {
    const result = freshShell(step.command);
    assert.equal(result.status, 0, result.stderr);
    assert.ok(fs.existsSync(dir + "/" + step.id + ".conf"));
  }
  assert.equal(freshShell(fresh.pdLaunch.steps.service[0].command).stdout, dir + "/p.conf");
  assert.equal(freshShell(fresh.pdLaunch.steps.service[1].command).stdout, dir + "/provider.conf");
  const reused = render(dir, preset, addresses);
  for (const step of [...reused.pdLaunch.steps.config, ...reused.pdLaunch.steps.service,
      ...reused.pdLaunch.preflight, ...fresh.pdLaunch.preflight, fresh.prefill, fresh.decode, reused.prefill, reused.decode]) {
    const result = freshShell(step.command);
    assert.equal(result.status, 0, result.stderr);
  }
  const approved = fs.readFileSync(dir + "/d.conf", "utf8");
  assert.equal(approved, text + "\n");
  const unsafe = approved.replace(force + "=false", force + " = true");
  fs.writeFileSync(dir + "/d.conf", unsafe);
  assert.notEqual(freshShell(reused.decode.command).status, 0);
  assert.equal(fs.readFileSync(dir + "/d.conf", "utf8"), unsafe);
  assert.equal(freshShell(reused.prefill.command).status, 0);
  assert.equal(run(reused.decode.command, { MMC_LOCAL_CONFIG_PATH: dir + "/p.conf" }).status, 0);
  const bound = render(dir, preset, { ...addresses, "hosts.d.MMC_LOCAL_CONFIG_PATH": dir + "/p.conf" });
  assert.equal(run(bound.decode.command, { MMC_LOCAL_CONFIG_PATH: dir + "/d.conf" }).status, 0);
});

test("new Memcache configs preserve the image template and never replace a personal file", (t) => {
  const { dir, run } = environment(t);
  const templates = path.join(dir, "image");
  fs.mkdirSync(templates);
  const contents = `# packaged default\nanother.setting = keep\n${force} = true\n`;
  fs.writeFileSync(path.join(templates, "mmc-local.conf"), contents);
  const preset = withPoolSteps();
  preset.pd_launch.pool_config[1].text = storage + "=true\nubsio.disk.path=/dev/simulated-d";
  const { pdLaunch } = render(dir, preset, { pool_mode: "new", SSD_DEVICE_PATH: "/dev/sample" });
  const [{ command }, inherited] = pdLaunch.steps.config;
  const env = { MEMCACHE_TEMPLATE_DIR: templates, MSYS2_ARG_CONV_EXCL: "*" };
  assert.doesNotMatch(inherited.file_content, /force_new_disk/);
  assert.match(inherited.warning, /WARNING.*force_new_disk/);
  assert.equal(run(inherited.command, env).status, 0);
  assert.ok(fs.readFileSync(inherited.path, "utf8").includes(force + " = true"));
  const first = run(command, env);
  assert.equal(first.status, 0, first.stderr);
  const target = path.join(dir, "mmc-local-p.conf");
  const output = fs.readFileSync(target, "utf8");
  assert.match(output, /^# packaged default\nanother\.setting = keep\n/m);
  assert.ok(output.includes(force + " = false"));
  assert.ok(output.includes("ubsio.disk.path = /dev/sample"));
  assert.equal(fs.readFileSync(path.join(templates, "mmc-local.conf"), "utf8"), contents);
  fs.writeFileSync(target, "existing approved file");
  assert.notEqual(run(command, env).status, 0);
  assert.equal(fs.readFileSync(target, "utf8"), "existing approved file");
  assert.match(pdLaunch.steps.service[0].command, /start-meta-service/);
});

test("new SSD workers use the overlay's initialization policy and their own readable INI", (t) => {
  const { dir, run } = environment(t);
  const preset = withPoolSteps();
  for (const config of preset.pd_launch.pool_config) {
    config.text = storage + "=true\n" + force + " = " + (config.id === "p") + "\nubsio.disk.path=/dev/simulated-" + config.id;
  }
  const fresh = render(dir, preset, { pool_mode: "new" });
  const template = dir + "/mmc-local.conf";
  fs.writeFileSync(template, force + " = false\n");
  for (const [role, policy] of [["prefill", "true"], ["decode", "false"]]) {
    const worker = fresh[role];
    const file = worker.processes[0].env.MMC_LOCAL_CONFIG_PATH;
    const config = fresh.pdLaunch.steps.config.find((step) => step.path === file);
    assert.ok(config.file_content.includes(force + " = " + policy));
    assert.doesNotMatch(config.command, /Complete first-time SSD initialization/);
    assert.doesNotMatch(worker.command, /python3|requires exactly one explicit/);
    const missing = run(worker.command);
    assert.notEqual(missing.status, 0);
    assert.doesNotMatch(missing.stdout, /worker-started/);
    const made = run(config.command, { MEMCACHE_TEMPLATE_DIR: dir, MSYS2_ARG_CONV_EXCL: "*" });
    assert.equal(made.status, 0, made.stderr);
    const prepared = fs.readFileSync(file, "utf8");
    assert.ok(prepared.includes(force + " = " + policy));
    const launched = run(worker.command);
    assert.equal(launched.status, 0, launched.stderr);
    assert.match(launched.stdout, /worker-started/);
    assert.equal(fs.readFileSync(file, "utf8"), prepared);
  }
  assert.equal(fs.readFileSync(template, "utf8"), force + " = false\n");
});

test("Qwen A2 selects SSD initialization per host, including late shell values", (t) => {
  const { dir, run } = environment(t);
  const preset = withPoolSteps();
  const variable = "MEMCACHE_FORCE_NEW_DISK";
  const text = storage + "=true\n" + force + " = ${MEMCACHE_FORCE_NEW_DISK}";
  preset.pd_launch.pool_config[0] = { ...preset.pd_launch.pool_config[0], memcache_template: false, text };
  const inputs = { pool_mode: "new" };
  const [file] = render(dir, preset, inputs).pdLaunch.steps.config;
  assert.equal(file.file_content, text);
  assert.match(file.warning, /clears.*SSD/);
  for (const value of ["", "unknown", "true; echo unsafe"]) {
    assert.notEqual(run(file.command, { [variable]: value }).status, 0);
    assert.equal(fs.existsSync(file.path), false);
    if (value) assert.throws(() => render(dir, preset, { ...inputs, ["hosts.pd0." + variable]: value }),
      /MEMCACHE_FORCE_NEW_DISK.*true or false/);
  }
  assert.equal(run(file.command, { [variable]: "false" }).status, 0);
  assert.ok(fs.readFileSync(file.path, "utf8").includes(force + " = false"));
  const bound = render(dir + "/bound", preset, { ...inputs, ["hosts.pd0." + variable]: "true" });
  const [config] = bound.pdLaunch.steps.config;
  assert.ok(config.file_content.includes(force + " = true"));
  assert.equal(run(config.command, { [variable]: "false" }).status, 0);
  assert.equal(fs.readFileSync(config.path, "utf8"), config.file_content + "\n");
  const reused = render(dir, preset, { pool_mode: "existing" }).pdLaunch;
  assert.ok(!reused.inputs.some((field) => field.variable === variable));
});

test("a new pool still guards SSD worker files omitted from Pool Config", (t) => {
  const { dir, run } = environment(t);
  const preset = withPoolSteps();
  preset.pd_launch.pool_config.pop();
  const fresh = render(dir, preset, { pool_mode: "new" });
  assert.equal(fresh.pdLaunch.pool_mode, "new");
  const file = fresh.decode.processes[0].env.MMC_LOCAL_CONFIG_PATH;
  fs.writeFileSync(file, force + "=true\n");
  const blocked = run(fresh.decode.command);
  assert.notEqual(blocked.status, 0);
  assert.match(blocked.stderr, /force_new_disk/);
  assert.doesNotMatch(blocked.stdout, /worker-started/);
  assert.equal(fs.readFileSync(file, "utf8"), force + "=true\n");
  fs.writeFileSync(file, force + "=false\n");
  assert.match(run(fresh.decode.command).stdout, /worker-started/);
});

test("new SSD initialization overrides reject duplicate keys and invalid literal values", () => {
  for (const value of ["unknown", "false\n" + force + "=true", "true\n" + force.toUpperCase() + "=false"]) {
    const preset = withPoolSteps();
    preset.pd_launch.pool_config[0].text = force + "=" + value;
    assert.throws(() => render("/site", preset, { pool_mode: "new" }), /force_new_disk|unique INI/);
  }
});

test("complete Memcache INIs preserve overlay comments, formatting and custom keys without interpreting site input", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("dram", true);
  const text = ["# Site settings", "  sdk.custom-key  = $VALUE", "", "; components", storage + "=false"].join("\n");
  preset.pd_launch.pool_config = [{ id: "local", path: "$MEMCACHE_CONFIG_DIR/mmc-local.conf", memcache_template: false, text }];
  const value = "region's \"$HOME\" %s `name`";
  const config = (inputs) => render(dir, preset, { pool_mode: "new", ...inputs }).pdLaunch.steps.config[0];
  const step = config({ VALUE: value });
  assert.equal(step.file_content, text.replace("$VALUE", () => value));
  assert.equal(step.format, "ini");
  assert.doesNotMatch(step.command, /find_spec|MEMCACHE_TEMPLATE_DIR/);
  assert.equal(run(step.command).status, 0);
  assert.equal(fs.readFileSync(step.path, "utf8"), step.file_content + "\n");
  const injected = "ok\n" + storage + "=true";
  assert.throws(() => config({ VALUE: injected }), /single-line INI/);
  const late = config({ MEMCACHE_CONFIG_DIR: dir + "/late" });
  assert.equal(late.file_content, text);
  assert.notEqual(run(late.command, { VALUE: injected }).status, 0);
  assert.equal(fs.existsSync(late.path), false);
});

test("Pool Config rejects unsafe DRAM template settings before publishing a LocalService file", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("dram", true);
  const source = dir + "/image/mmc-local.conf";
  fs.mkdirSync(path.dirname(source));
  preset.pd_launch.pool_config = [{ id: "local", path: "$MEMCACHE_CONFIG_DIR/mmc-local.conf",
    memcache_template: "mmc-local.conf", text: "ock.mmc.log_level = info" }];
  for (const [clientOnly, contents] of [[false, step5 + storage + "=true\n"], [true, step5]]) {
    preset.pd_launch.memcache_client_only = clientOnly;
    fs.writeFileSync(source, contents);
    const [step] = render(dir, preset, { pool_mode: "new" }).pdLaunch.steps.config;
    const rejected = run(step.command, { MEMCACHE_TEMPLATE_DIR: path.dirname(source) });
    assert.notEqual(rejected.status, 0);
    assert.match(rejected.stderr, clientOnly ? /dram\.size/ : /storage\.enabled/);
    assert.equal(fs.existsSync(step.path), false);
    assert.equal(fs.readFileSync(source, "utf8"), contents);
  }
});

test("new DRAM workers check their actual files even if Pool Config failed or used another shell", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("dram", true);
  preset.roles.prefill.processes[0].host = "p";
  preset.roles.decode.processes[0].host = "d";
  for (const role of Object.values(preset.roles)) role.env.MMC_LOCAL_CONFIG_PATH = "$MMC_LOCAL_CONFIG_PATH";
  Object.assign(preset.pd_launch, { hosts: ["p", "d"], proxy: { host: "p" },
    pool_config: [{ id: "local", roles: ["prefill"], path: "$MMC_LOCAL_CONFIG_PATH", memcache_template: false, text: step5 }] });
  const fresh = render(dir, preset, { HOST_P: "127.0.0.1", HOST_D: "127.0.0.2", pool_mode: "new" });
  assert.doesNotMatch(fresh.prefill.command, /python3/);
  assert.notEqual(run("unset MMC_LOCAL_CONFIG_PATH\n" + fresh.prefill.command).status, 0);
  const [config] = fresh.pdLaunch.steps.config;
  const prepared = { MMC_LOCAL_CONFIG_PATH: dir + "/prepared.conf" };
  const stale = { MMC_LOCAL_CONFIG_PATH: dir + "/stale.conf" };
  const unsafe = step5 + storage + "=true\n" + force + "=true\n";
  fs.writeFileSync(stale.MMC_LOCAL_CONFIG_PATH, unsafe);
  assert.notEqual(run(config.command, stale).status, 0, "must not overwrite an existing file");
  assert.equal(fs.readFileSync(stale.MMC_LOCAL_CONFIG_PATH, "utf8"), unsafe);
  assert.equal(run(config.command, prepared).status, 0);
  for (const worker of [fresh.prefill, fresh.decode]) {
    assert.match(run(worker.command, prepared).stdout, /worker-started/);
    for (const contents of [unsafe, "", step5 + storage + "=false\n" + storage + "=true\n",
      step5 + storage.toUpperCase() + "=false", step5 + storage + ":false"]) {
      fs.writeFileSync(stale.MMC_LOCAL_CONFIG_PATH, contents);
      const refused = run(worker.command, stale);
      assert.notEqual(refused.status, 0, contents);
      assert.doesNotMatch(refused.stdout, /worker-started/);
      assert.equal(fs.readFileSync(stale.MMC_LOCAL_CONFIG_PATH, "utf8"), contents);
    }
  }
  assert.deepEqual(fresh.pdLaunch.preflight.map(({ host }) => host), ["p", "d"]);
});

test("Memcache worker env cannot redirect a checked config directory in either export order", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("ssd", true);
  const local = preset.roles.decode.env.MMC_LOCAL_CONFIG_PATH;
  const alternate = { MEMCACHE_CONFIG_DIR: dir + "/unrelated" };
  for (const env of [{ MMC_LOCAL_CONFIG_PATH: local, ...alternate }, { ...alternate, MMC_LOCAL_CONFIG_PATH: local }]) {
    preset.roles.decode.env = env;
    assert.throws(() => render("", preset), /MEMCACHE_CONFIG_DIR/);
  }
  fs.writeFileSync(dir + "/mmc-local.conf", force + "=false\n");
  for (const [binding, value] of [["", "$MEMCACHE_CONFIG_DIR"], [dir, dir]]) {
    preset.roles.decode.env = { MMC_LOCAL_CONFIG_PATH: local, MEMCACHE_CONFIG_DIR: value };
    const command = render(binding, preset).decode.command;
    const result = run(command, { MEMCACHE_CONFIG_DIR: dir });
    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, /worker-started/);
  }
});

test("existing Memcache checks the approved worker files and probes their actual endpoints", async (t) => {
  const { dir, run } = environment(t);
  const preset = withPoolSteps();
  const { pdLaunch, prefill, decode } = render(dir, preset);
  assert.equal(pdLaunch.pool_mode, "existing");
  assert.doesNotMatch(JSON.stringify(pdLaunch), /start-meta-service|mkdir -p/);
  assert.match(pdLaunch.steps.container.hosts[0].host_prep, /^test -d/m);
  const listener = net.createServer((socket) => socket.end());
  await new Promise((resolve, reject) => listener.once("error", reject).listen(0, "127.0.0.1", resolve));
  t.after(() => listener.close());
  const endpoint = "tcp://127.0.0.1:" + listener.address().port;
  const endpoints = "ock.mmc.meta_service_url = " + endpoint + "\nock.mmc.local_service.config_store_url = " + endpoint + "\n";
  const safe = endpoints + force + " = false\n";
  const p = path.join(dir, "mmc-local-p.conf");
  const d = path.join(dir, "mmc-local-d.conf");
  fs.writeFileSync(p, safe);
  const [checkP, checkD] = pdLaunch.steps.config;
  assert.equal(run(checkP.command).status, 0);
  const safeSetting = force + " = false";
  for (const setting of [force + " = true", "", force + " = unknown", safeSetting + "\n" + safeSetting, safeSetting]) {
    const approved = endpoints + setting + "\n";
    fs.writeFileSync(d, approved);
    const shouldPass = setting === safeSetting;
    // P and D share the host. A copied worker must guard both files without a prior Config step.
    for (const worker of [prefill, decode]) {
      const result = run(worker.command);
      assert.equal(result.status === 0, shouldPass, result.stderr);
      assert.equal(result.stdout.includes("worker-started"), shouldPass);
    }
    assert.equal(run(checkD.command).status === 0, shouldPass);
    assert.equal(fs.readFileSync(d, "utf8"), approved);
    assert.equal(fs.readFileSync(p, "utf8"), safe);
  }
  const probe = run(pdLaunch.steps.service[0].command);
  assert.equal(probe.status, 0, probe.stderr);
  assert.ok(probe.stdout.includes(endpoint));
  fs.writeFileSync(d, force + " = false\n");
  assert.notEqual(run(pdLaunch.steps.service[0].command).status, 0);
});

test("a Memcache preset without image templates always selects the read-only existing pool steps", () => {
  const preset = withPoolSteps();
  delete preset.pd_launch.pool_config[0].memcache_template;
  const { pdLaunch } = render("/etc/site", preset, { pool_mode: "new" });
  assert.equal(pdLaunch.pool_mode, "existing");
  assert.equal(pdLaunch.can_create_pool, false);
  assert.doesNotMatch(JSON.stringify(pdLaunch.steps), /start-meta-service|cat >|os\.link\(/);
});

// DeepSeek-V4.1-Flash §5.3.2: the embedded clients contribute 0 GB. Independent
// LocalServices on both hosts own the 200 GB DRAM allocation and optional SSD.
test("standalone providers and 0 GB clients use separate files and storage checks on each host", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("dram", true);
  const client = "mmc-local.conf", provider = "mmc-local-standalone.conf";
  const providerReady = 'Wait for "Successfully initialized Memcache" on both providers.';
  const inputs = {};
  const services = [];
  for (const [role, host] of [["prefill", "p"], ["decode", "d"]]) {
    preset.roles[role].processes[0].host = host;
    inputs["hosts." + host + ".address"] = "127.0.0.1";
    inputs["hosts." + host + ".MEMCACHE_CONFIG_DIR"] = dir + "/" + host;
    services.push({ id: "provider-" + host, host, memcache_config: "provider", memcache_storage: "ssd",
      ready_when: providerReady, command: 'echo "provider-started $MMC_LOCAL_CONFIG_PATH"' });
  }
  const clientText = step5.replace("device_urma", "device_sdma").replace("64GB", "0GB") + "ock.mmc.local_service.max.dram.size=1024GB\n";
  const providerText = clientText.replace("0GB", "200GB") + storage + "=true\n" + force + "=true";
  Object.assign(preset.pd_launch, { hosts: ["p", "d"], proxy: { host: "p" }, pool_service: services, memcache_client_only: true,
    pool_config: [
      { id: "client", path: "$MEMCACHE_CONFIG_DIR/" + client, memcache_template: false, text: clientText },
      { id: "provider", path: "$MEMCACHE_CONFIG_DIR/" + provider, memcache_template: false, text: providerText },
    ] });
  const dram = structuredClone(preset);
  for (const service of dram.pd_launch.pool_service) service.memcache_storage = "dram";
  dram.pd_launch.pool_config[1].text = clientText.replace("0GB", "200GB") + storage + "=false";
  const memoryPool = render(dir, dram, { ...inputs, pool_mode: "new",
    "hosts.p.MEMCACHE_CONFIG_DIR": dir + "/dram-p", "hosts.d.MEMCACHE_CONFIG_DIR": dir + "/dram-d" });
  for (const step of memoryPool.pdLaunch.steps.config) {
    const made = run(step.command);
    assert.equal(made.status, 0, made.stderr);
  }
  for (const worker of [memoryPool.prefill, memoryPool.decode]) {
    assert.doesNotMatch(worker.command, /python3/);
    assert.ok(worker.command.includes("mmc-local.conf"));
    assert.match(run(worker.command).stdout, /worker-started/);
    const file = worker.processes[0].env.MMC_LOCAL_CONFIG_PATH;
    for (const stale of [clientText.replace("0GB", "200GB"), clientText + "ock.mmc.local_service.hbm.size=1GB\n",
      clientText.replace(/^ock\.mmc\.local_service\.dram\.size.*\n/m, "")]) {
      fs.writeFileSync(file, stale);
      const refused = run(worker.command);
      assert.notEqual(refused.status, 0, stale);
      assert.doesNotMatch(refused.stdout, /worker-started/);
      assert.equal(fs.readFileSync(file, "utf8"), stale);
    }
  }
  const { pdLaunch: fresh, decode: freshDecode } = render(dir, preset,
    { ...inputs, pool_mode: "new", MMC_LOCAL_CONFIG_PATH: "/different/client.conf" });
  assert.equal(fresh.pool_mode, "new");
  const missing = run(fresh.steps.service[0].command);
  assert.notEqual(missing.status, 0);
  assert.doesNotMatch(missing.stdout, /provider-started/);
  for (const step of fresh.steps.config) {
    const made = run(step.command);
    assert.equal(made.status, 0, made.stderr);
    assert.notEqual(run(step.command).status, 0, "cannot replace an approved file");
  }
  for (const service of fresh.steps.service) {
    assert.ok(service.description.includes(providerReady));
    assert.ok(service.command.includes(providerReady));
    assert.doesNotMatch(service.command, /requires exactly one explicit/);
    const file = dir + "/" + service.host + "/" + provider;
    assert.equal(fs.readFileSync(file, "utf8"), providerText + "\n");
    const started = run(service.command);
    assert.equal(started.status, 0, started.stderr);
    assert.ok(started.stdout.includes("provider-started " + file));
  }
  assert.doesNotMatch(freshDecode.command, /python3|mmc-local-standalone/);
  assert.match(run(freshDecode.command).stdout, /worker-started/);
  const existing = render(dir, preset, inputs);
  assert.equal(existing.pdLaunch.pool_mode, "existing");
  for (const { host, paths } of existing.pdLaunch.preflight) {
    assert.deepEqual(paths, [client, provider].map((file) => dir + "/" + host + "/" + file));
    const check = existing.pdLaunch.steps.service.find((step) => step.host === host);
    assert.ok(check.command.includes(dir + "/" + host));
    for (const file of paths) assert.ok(check.command.includes(path.basename(file)));
    assert.ok(check.description.includes(providerReady));
    assert.doesNotMatch(check.command, /provider-started/);
    // Supply separate, approved reuse settings in place of the new-pool example.
    fs.writeFileSync(paths[1], providerText.replace(force + "=true", force + "=false") + "\n");
  }
  const dProvider = dir + "/d/" + provider, dClient = dir + "/d/" + client;
  const approved = fs.readFileSync(dProvider, "utf8"), clientBytes = fs.readFileSync(dClient, "utf8");
  const startedWorker = run(existing.decode.command);
  assert.equal(startedWorker.status, 0, startedWorker.stderr);
  const configCheck = existing.pdLaunch.steps.config.find((step) => step.path === dProvider);
  for (const value of ["true", "unknown", "", "false\n" + force + "=true"]) {
    const invalid = approved.replace(force + "=false", value ? force + " = " + value : "");
    assert.notEqual(invalid, approved);
    fs.writeFileSync(dProvider, invalid);
    for (const command of [existing.decode.command, configCheck.command]) {
      const result = run(command);
      assert.notEqual(result.status, 0);
      assert.ok(result.stderr.includes(provider));
      assert.doesNotMatch(result.stdout, /(?:worker|provider)-started/);
    }
    assert.equal(fs.readFileSync(dProvider, "utf8"), invalid);
    assert.equal(fs.readFileSync(dClient, "utf8"), clientBytes);
    assert.equal(run(existing.prefill.command).status, 0);
  }
  fs.writeFileSync(dProvider, approved);
  fs.writeFileSync(dClient, clientBytes.replace("dram.size = 0GB", "dram.size = 200GB"));
  assert.notEqual(run(existing.decode.command).status, 0, "embedded clients cannot reserve the provider's capacity");
  assert.notEqual(run(freshDecode.command).status, 0, "SSD pools still check the embedded client at startup");
  fs.writeFileSync(dClient, clientBytes + "ock.mmc.local_service.hbm.size=1GB\n");
  assert.notEqual(run(existing.decode.command).status, 0);
  for (const zero of ["0", "0GB", "0.0GB"]) {
    const contents = clientBytes.replace("dram.size = 0GB", "dram.size = " + zero) +
      "ock.mmc.local_service.hbm.size=" + zero + "\n" + force + "=true\nubsio.disk.path=/dev/simulated\n";
    fs.writeFileSync(dClient, contents);
    const started = run(existing.decode.command);
    assert.equal(started.status, 0, started.stderr);
    assert.equal(fs.readFileSync(dClient, "utf8"), contents);
  }
  fs.writeFileSync(dClient, clientBytes.replace(/^ock\.mmc\.local_service\.dram\.size.*\n/m, ""));
  assert.notEqual(run(existing.decode.command).status, 0, "the SDK's default DRAM capacity is not a zero-capacity client");
  fs.writeFileSync(dClient, clientBytes + storage + "=true\n");
  assert.notEqual(run(existing.decode.command).status, 0, "the client must not silently enable SSD storage");
  preset.pd_launch.pool_config[1].roles = ["prefill"];
  assert.throws(() => render(dir, preset, inputs), /LocalService memcache_config on its host/);
});

test("only Memcache presets can select an explicit storage mode", () => {
  for (const mode of ["auto", "", null, true]) {
    const preset = presetFor(mode);
    assert.throws(() => validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 }), /memcache_storage/);
  }
  for (const mode of ["dram", "ssd"]) {
    const preset = presetFor(mode);
    preset.select.kv_offload = "ascend_store_mooncake";
    assert.throws(() => validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 }), /memcache_storage/);
  }
});

test("DRAM guard accepts the documented LocalService files and checks both roles before either starts", (t) => {
  const { dir, run } = environment(t);
  const result = render(dir, presetFor("dram"));
  const [check] = result.pdLaunch.preflight;
  const [p, d] = check.paths;
  assert.equal(check.paths.length, 2);
  for (const file of check.paths) assert.equal(path.dirname(file), dir);
  fs.writeFileSync(p, step5.replace("64GB", "2.5GB") + force + "=true\nubsio.disk.path=/dev/simulated-p\n");
  fs.writeFileSync(d, glm.replace("40GB", "134217728") + "\nubsio.mem.size_in_gb=10\n");
  const originals = [p, d].map((file) => fs.readFileSync(file));
  const commands = [check.command, result.prefill.command, result.decode.command];
  for (const [i, command] of commands.entries()) {
    const ok = run(command);
    assert.equal(ok.status, 0, ok.stderr);
    if (i) assert.match(ok.stdout, /worker-started/);
    assert.deepEqual([p, d].map((file) => fs.readFileSync(file)), originals);
  }
  for (const file of [p, d]) {
    const before = fs.readFileSync(file, "utf8");
    const enabled = before.includes(storage) ? before.replace(storage + " = false", storage + " = true") : before + storage + " = true\n";
    fs.writeFileSync(file, enabled);
    const invalid = [p, d].map((file) => fs.readFileSync(file));
    for (const command of commands) {
      const stopped = run(command);
      assert.equal(stopped.status, 1, stopped.stderr);
      assert.ok(stopped.stderr.includes(path.basename(file)));
      assert.doesNotMatch(stopped.stdout, /worker-started/);
      assert.deepEqual([p, d].map((file) => fs.readFileSync(file)), invalid);
    }
    assert.equal(fs.readFileSync(file, "utf8"), enabled);
    fs.writeFileSync(file, before);
  }
});

test("DRAM preflight checks only the storage mode and leaves other LocalService settings to the SDK", (t) => {
  const { dir, run } = environment(t);
  const rendered = render(dir, presetFor("dram", true));
  const [check] = rendered.pdLaunch.preflight;
  assert.equal(check.paths.length, 1, "the shared P/D config is checked once");
  const [file] = check.paths;
  assert.equal(path.dirname(file), dir);
  assert.equal(fs.existsSync(file), false);
  for (const command of [check.command, rendered.prefill.command, rendered.decode.command]) {
    const missing = run(command);
    assert.equal(missing.status, 1, missing.stderr);
    assert.doesNotMatch(missing.stdout, /worker-started/);
    assert.equal(fs.existsSync(file), false);
  }
  for (const text of [step5 + storage + "=true", step5 + storage + "=off", glm + "\n" + storage + "=false",
    step5 + storage.toUpperCase() + "=true", step5 + storage.toUpperCase() + "=false",
    step5 + storage + ":false", step5 + storage, step5 + storage + "=false\n" + storage + "=true"]) {
    fs.writeFileSync(file, text);
    const result = run(check.command);
    assert.equal(result.status, 1, text);
    assert.ok(result.stderr.includes(path.basename(file)));
    assert.equal(fs.readFileSync(file, "utf8"), text);
  }
  // SDK configuration validation is deliberately outside this safety check.
  for (const contents of ["", storage + "=false", step5, glm,
    step5.replace("64GB", "2.5GB"), step5.replace("64GB", "134217728"),
    glm + "\n" + force + "=true\nubsio.disk.path=/dev/simulated\nubsio.mem.size_in_gb=10\n",
    step5.replace("64GB", "sdk-owned-size").replace("device_urma", "sdk-owned-protocol")]) {
    fs.writeFileSync(file, contents);
    const accepted = run(check.command);
    assert.equal(accepted.status, 0, accepted.stderr);
    assert.equal(fs.readFileSync(file, "utf8"), contents);
  }
});

test("DRAM workers load their host's prepared config directly and check it when reusing the pool", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("dram", true);
  preset.roles.prefill.processes[0].host = "p";
  preset.roles.decode.processes[0].host = "d";
  Object.assign(preset.pd_launch, { hosts: ["p", "d"], proxy: { host: "p" },
    pool_config: [{ id: "local", path: "$MEMCACHE_CONFIG_DIR/mmc-local.conf", memcache_template: false, text: step5 }],
  });
  const inputs = {};
  for (const host of ["p", "d"]) {
    fs.mkdirSync(dir + "/" + host);
    inputs["hosts." + host + ".address"] = "127.0.0.1";
    inputs["hosts." + host + ".MEMCACHE_CONFIG_DIR"] = dir + "/" + host;
  }
  const fresh = render(dir, preset, { ...inputs, pool_mode: "new" });
  assert.equal(fresh.pdLaunch.pool_mode, "new");
  fs.writeFileSync(path.join(dir, "vllm"), '#!/bin/sh\necho "worker-started $MMC_LOCAL_CONFIG_PATH"\ncat "$MMC_LOCAL_CONFIG_PATH"\n');
  for (const [role, host] of [["prefill", "p"], ["decode", "d"]]) {
    const file = dir + "/" + host + "/mmc-local.conf";
    const config = fresh.pdLaunch.steps.config.find((step) => step.host === host);
    assert.equal(config.path, file);
    const prepared = run(config.command);
    assert.equal(prepared.status, 0, prepared.stderr);
    const bytes = fs.readFileSync(file, "utf8");
    const command = fresh[role].command;
    assert.doesNotMatch(command, /python3|ock\.mmc\.meta_service_url/);
    const launched = run(command, { MMC_LOCAL_CONFIG_PATH: "/unrelated.conf" });
    assert.equal(launched.status, 0, launched.stderr);
    assert.equal(launched.stdout, "worker-started " + file + "\n" + bytes);
    assert.equal(fs.readFileSync(file, "utf8"), bytes);
  }
  const result = render(dir, preset, inputs);
  assert.equal(result.pdLaunch.pool_mode, "existing");
  assert.equal(result.pdLaunch.steps.config.length, 2);
  const files = result.pdLaunch.preflight.map(({ paths }) => paths[0]);
  fs.writeFileSync(files[0], step5.replace("64GB", "2.5GB"));
  fs.writeFileSync(files[1], glm.replace("40GB", "134217728"));
  for (const [index, role] of ["prefill", "decode"].entries()) {
    const own = files[index], other = files[1 - index];
    const configStep = result.pdLaunch.steps.config.find((step) => step.path === own);
    const check = result.pdLaunch.preflight[index];
    assert.equal(result[role].processes[0].env.MMC_LOCAL_CONFIG_PATH, own);
    assert.ok(!result[role].command.includes(other));
    const before = fs.readFileSync(own, "utf8"), otherBytes = fs.readFileSync(other);
    for (const command of [check.command, configStep.command, result[role].command]) {
      const accepted = run(command);
      assert.equal(accepted.status, 0, accepted.stderr);
    }
    const enabled = before.includes(storage) ? before.replace(storage + " = false", storage + " = true") : before + storage + "=true\n";
    fs.writeFileSync(own, enabled);
    for (const command of [check.command, configStep.command, result[role].command]) {
      const stopped = run(command);
      assert.equal(stopped.status, 1, stopped.stderr);
      assert.ok(stopped.stderr.replaceAll(path.sep, "/").includes(own));
      assert.doesNotMatch(stopped.stdout, /worker-started/);
      assert.equal(fs.readFileSync(own, "utf8"), enabled);
      assert.deepEqual(fs.readFileSync(other), otherBytes);
    }
    assert.equal(run(result[index ? "prefill" : "decode"].command).status, 0);
    fs.writeFileSync(own, before);
  }
});

test("unspecified and explicit SSD both retain the existing disk reuse guard", (t) => {
  const { dir, run } = environment(t);
  const [existing] = render(dir, presetFor()).pdLaunch.preflight;
  const [ssd] = render(dir, presetFor("ssd")).pdLaunch.preflight;
  assert.deepEqual(ssd, existing);
  for (const file of ssd.paths) fs.writeFileSync(file, glm);
  assert.equal(run(ssd.command).status, 1, "a DRAM-only file cannot opt out through SSD mode");
  const safe = storage + "=true\nubsio.disk.path=/dev/loop0\n" + force + "=false\n";
  for (const file of ssd.paths) fs.writeFileSync(file, safe);
  const ok = run(ssd.command);
  assert.equal(ok.status, 0, ok.stderr);
  for (const file of ssd.paths) assert.equal(fs.readFileSync(file, "utf8"), safe);
});

test("a colocated live-only Decode starts without a cache file; Prefill still rejects unsafe SSD reuse", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("ssd"), decode = preset.roles.decode;
  const live = JSON.parse(decode.args[1]);
  decode.args[1] = JSON.stringify({ kv_connector: "MultiConnector", kv_role: live.kv_role,
    kv_connector_extra_config: { connectors: [live] } });
  delete decode.processes[0].lookup_id;
  const result = render(dir, preset);
  const [check] = result.pdLaunch.preflight;
  const file = dir + "/mmc-local-p.conf";
  assert.deepEqual(check.paths, [file]);
  const unsafe = force + "=true\n";
  fs.writeFileSync(file, unsafe);
  for (const command of [check.command, result.prefill.command]) {
    const blocked = run(command);
    assert.equal(blocked.status, 1, blocked.stderr);
    assert.doesNotMatch(blocked.stdout, /worker-started/);
  }
  assert.equal(fs.readFileSync(file, "utf8"), unsafe);
  const independent = run(result.decode.command);
  assert.equal(independent.status, 0, independent.stderr);
  assert.match(independent.stdout, /worker-started/);
  fs.writeFileSync(file, force + "=false\n");
  const allowed = run(result.prefill.command);
  assert.equal(allowed.status, 0, allowed.stderr);
  assert.match(allowed.stdout, /worker-started/);
});
