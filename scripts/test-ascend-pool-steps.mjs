import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { attachPoolContainers, renderAscendPoolLaunch, validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";
import { dockerMetaForDevices } from "../src/lib/command-synthesis.js";
import { poolConfigView } from "../src/lib/pool-stage-view.js";
import { memcachePdPreset } from "./fixtures/ascend-pool.mjs";

const meta = {
  isNpu: true, image: "quay.io/ascend/vllm-ascend:test", npuDeviceCount: 8, shmSize: "128g",
  gpuFlags: "--device /dev/davinci0 \\\n  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver",
};

function mooncakePreset() {
  const preset = memcachePdPreset();
  preset.select.kv_offload = "ascend_store_mooncake";
  for (const role of ["prefill", "decode"]) {
    preset.roles[role].args[1] = JSON.stringify({ kv_connector: "MooncakeConnectorV2", kv_role: role === "prefill" ? "kv_producer" : "kv_consumer" });
    preset.roles[role].env = { MOONCAKE_CONFIG_PATH: "${MOONCAKE_CONFIG_PATH}" };
  }
  Object.assign(preset.pd_launch, {
    container: {
      note: "Pooling adds the HCCN config and the local SSD directory.",
      host_prep: 'mkdir -p "$MOONCAKE_SSD_DIR"',
      shm_size: "100g",
      volumes: ["/etc/hccn.conf:/etc/hccn.conf:ro", "${MOONCAKE_SSD_DIR}:/nvme/mooncake_offload"],
      passthrough_env: ["MEMCACHE_CONFIG_DIR"],
    },
    pool_config: [{ id: "mooncake", label: "mooncake.json", path: "$MOONCAKE_CONFIG_PATH", default: "/etc/mooncake/mooncake.json",
      content: { master_server_address: "${HOST_PD0}:50088", ssd_offload_path: "/nvme/mooncake_offload" } }],
    pool_service: [{ id: "master", label: "Mooncake Master", host: "pd0", description: "One per pool.",
      command: "mooncake_master \\\n  --port 50088" }],
  });
  return preset;
}

function render(preset, poolInputs = {}) {
  validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 });
  return renderAscendPoolLaunch({ preset, poolInputs, selectedConnector: "mooncake_ascend",
    proxy: { script: "proxy.py", display_name: "Proxy" },
    build(role) {
      const transfer = JSON.parse(preset.roles[role].args[1]);
      return { env: { ...preset.roles[role].env }, argv: ["vllm", "serve", "model", "--kv-transfer-config", JSON.stringify(transfer)] };
    } });
}

test("container step adds the pool mounts to the hardware flags", () => {
  const { pdLaunch } = render(mooncakePreset(), { MOONCAKE_SSD_DIR: "/data/nvme/mooncake_offload" });
  const [host] = pdLaunch.steps.container.hosts;
  assert.deepEqual(host.npu_ids, [0, 1]);
  assert.deepEqual(host.volumes, ["/etc/hccn.conf:/etc/hccn.conf:ro", "/data/nvme/mooncake_offload:/nvme/mooncake_offload"]);
  assert.equal(host.host_prep, 'export MOONCAKE_SSD_DIR=/data/nvme/mooncake_offload\nmkdir -p "$MOONCAKE_SSD_DIR"');
  assert.ok(pdLaunch.inputs.some((input) => input.key === "hosts.pd0.MOONCAKE_SSD_DIR"));
  const a2 = { ...meta, npuHardwareId: "ascend_910b", ascendVolumes: ["/etc/hccn.conf"], ascendMemlock: true };
  const command = attachPoolContainers(pdLaunch, a2, dockerMetaForDevices).steps.container.hosts[0].command;
  assert.match(command, /^# Pooling adds the HCCN config and the local SSD directory\.\n/);
  assert.match(command, /# Check .*host devices.*mount source.*file or directory\.\n# Docker -v .*directory.*missing.*\ndocker run /);
  assert.doesNotMatch(command, /--privileged/);
  assert.equal(command.split("-v /etc/hccn.conf:/etc/hccn.conf:ro").length, 2);
  assert.match(command, /--ulimit memlock=-1:-1/);
  assert.match(command, /--device \/dev\/devmm_svm\b/);
  assert.doesNotMatch(command, /--device \/dev\/davinci2\b/);
  assert.match(command, /--net=host \\\n  --shm-size=100g \\\n/);
  assert.match(command, /--device \/dev\/davinci1 /);
  assert.match(command, /-v \/etc\/hccn\.conf:\/etc\/hccn\.conf:ro \\\n/);
  assert.match(command, /-e MEMCACHE_CONFIG_DIR \\\n/);
  assert.match(command, /set -eu\n: "\$\{MEMCACHE_CONFIG_DIR:\?Set this value in the Endpoints panel or export it on the host before pasting\}"\n/);
  assert.doesNotMatch(command, /MOONCAKE_SSD_DIR:\?/);
  assert.match(command, /docker run -it --name "\$NAME" \\\n/);
  assert.match(command, /"\$IMAGE" bash$/);
  assert.equal(command.match(/(?:^|\s)-it(?=\s|$)/g).length, 1);
  // Without a site value the variable stays for the pasting shell to supply.
  const unbound = attachPoolContainers(render(mooncakePreset()).pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  assert.match(unbound, /-v "\$\{MOONCAKE_SSD_DIR\}":\/nvme\/mooncake_offload \\\n/);
  assert.equal(attachPoolContainers(undefined, meta, dockerMetaForDevices), undefined);
});

test("950DT pools can discover their topology without a rootinfo file", () => {
  const preset = memcachePdPreset();
  preset.pd_launch.container = { volumes: ["/etc/hixlep:/etc/hixlep:ro"] };
  const { pdLaunch } = render(preset);
  const dt = { ...meta, npuHardwareId: "ascend_950dt_8x", ascendPdVolumes: ["/etc/hixlep"] };
  const [host] = attachPoolContainers(pdLaunch, dt, dockerMetaForDevices).steps.container.hosts;
  for (const resource of ["/dev/ummu", "/dev/uburma", "/usr/bin/urma_admin:/usr/bin/urma_admin:ro",
    "/etc/hixlep:/etc/hixlep:ro", "--ulimit memlock=-1:-1"]) {
    assert.equal(host.command.split(resource).length, 2, resource);
  }
  assert.doesNotMatch(host.command, /--privileged|hccl_rootinfo|route\.conf|devmm_svm|hccn\.conf/);
});

test("only A2 and A3 pools require hccn.conf by default", () => {
  const file = "/etc/hccn.conf";
  const binding = file + ":" + file + ":ro";
  const command = (id, extra = {}, volumes = []) => {
    const preset = memcachePdPreset();
    preset.pd_launch.container = { volumes };
    const hw = { ...meta, npuHardwareId: id, ...extra };
    const launch = attachPoolContainers(render(preset).pdLaunch, hw, dockerMetaForDevices);
    return launch.steps.container.hosts[0].command;
  };
  for (const id of ["ascend_910b", "ascend_910c"]) {
    assert.ok(command(id).includes(binding), id);
  }
  for (const id of ["ascend_950dt", "ascend_950dt_8x", "ascend_950pr_8x"]) {
    assert.ok(!command(id).includes(file), id);
    for (const output of [command(id, { ascendVolumes: [file] }), command(id, { ascendPdVolumes: [file] }),
      command(id, {}, [binding]), command(id, { ascendPdVolumes: [file] }, [binding])]) {
      assert.equal(output.split(binding).length, 2, id);
    }
  }
});

test("pool mounts ignore trailing slashes on static host paths and preserve shell templates", () => {
  const preset = memcachePdPreset();
  const hardware = { ...meta, ascendDevices: ["/dev/accel/aux-1"], ascendVolumes: ["/var/log/npu"], ascendPdVolumes: ["/opt/vendor/pd"] };
  function command(logs) {
    preset.pd_launch.container = {
      devices: ["/dev/accel/aux-1"],
      volumes: [logs, "/opt/vendor/pd/:/opt/vendor/pd:ro", "/data/${CACHE_DIR:-}/:/cache"],
    };
    const { pdLaunch } = render(preset);
    return attachPoolContainers(pdLaunch, hardware, dockerMetaForDevices).steps.container.hosts[0].command;
  }
  const docker = command("/var/log/npu///:/usr/slog/:rw");
  assert.equal(docker.split("--device /dev/accel/aux-1").length, 2);
  for (const source of ["/var/log/npu", "/opt/vendor/pd"]) {
    assert.equal(docker.split("-v " + source).length, 2, source);
  }
  assert.ok(docker.includes('-v /data/"${CACHE_DIR:-}"/:/cache'));
  for (const conflict of ["/other/:/usr/slog", "/var/log/npu/:/usr/slog:ro"]) {
    assert.throws(() => command(conflict), /conflicting mounts for \/usr\/slog/);
  }
});

test("pool container IPC and shared memory overrides take precedence over hardware defaults", () => {
  for (const [container, hardware, expected] of [
    [{ shm_size: "128g" }, { ipc: "host" }, "--shm-size=128g"],
    [{ ipc: "host" }, { shmSize: "64g" }, "--ipc=host"],
    [{}, { ipc: "host" }, "--ipc=host"],
    [{}, { shmSize: "64g" }, "--shm-size=64g"],
  ]) {
    const preset = memcachePdPreset();
    preset.pd_launch.container = container;
    const { pdLaunch } = render(preset);
    const [host] = attachPoolContainers(pdLaunch, { ...meta, ...hardware }, dockerMetaForDevices).steps.container.hosts;
    assert.deepEqual(host.command.match(/--(?:ipc|shm-size)=\S+/g), [expected]);
  }
});

test("Qwen 950DT merges hardware, URMA and pool bindings by container destination", () => {
  const preset = memcachePdPreset();
  const driver = "/usr/local/Ascend/driver";
  const configDir = "${MEMCACHE_CONFIG_DIR}:${MEMCACHE_CONFIG_DIR}";
  preset.pd_launch.container = {
    volumes: [driver + ":" + driver, "/usr/bin/urma_admin:/usr/bin/urma_admin", configDir],
    devices: ["/dev/ummu", "/dev/uburma", "${SSD_DEVICE_PATH}:${SSD_DEVICE_PATH}"],
  };
  function command() {
    const { pdLaunch } = render(preset, { MEMCACHE_CONFIG_DIR: "/cfg", SSD_DEVICE_PATH: "/dev/nvme1n1" });
    return attachPoolContainers(pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  }
  const docker = command();
  assert.equal(docker.split("-v " + driver + ":" + driver).length - 1, 1);
  for (const flag of ["-v /cfg:/cfg", "-v /usr/bin/urma_admin:/usr/bin/urma_admin", "--device /dev/ummu",
    "--device /dev/uburma", "--device /dev/nvme1n1:/dev/nvme1n1"]) assert.ok(docker.includes(flag));
  for (const conflict of ["/other:" + driver, driver + ":" + driver + ":ro"]) {
    preset.pd_launch.container.volumes[0] = conflict;
    assert.throws(command, /conflicting mounts for .*driver: hardware .* and pool preset/);
  }
  preset.pd_launch.container.volumes = ["/my-cache:/root/.cache/huggingface"];
  assert.throws(command, /conflicting mounts.*pool preset .* and model cache/);
});

function shellInTempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pool site values-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const windows = process.platform === "win32";
  const bash = windows ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  function run(command, env = {}) {
    const result = spawnSync(bash, [], {
      input: (windows ? 'python3() { python "$@"; }\n' : "") + command,
      cwd: dir, env: { ...process.env, ...env }, encoding: "utf8", timeout: 10000,
    });
    assert.ifError(result.error);
    assert.equal(result.status, 0, result.stderr);
    return result.stdout;
  }
  return { run, read: (name) => fs.readFileSync(path.join(dir, name), "utf8") };
}

test("container preparation and pool services use the same literal site path as the Docker volume", (t) => {
  const { run, read } = shellInTempDir(t);
  const preset = mooncakePreset();
  const site = "/data/cost$5/a b's \"cache\"";
  const inputs = { "hosts.pd0.MOONCAKE_SSD_DIR": site };
  preset.pd_launch.container.host_prep = 'printf %s "$MOONCAKE_SSD_DIR" > observed';
  preset.pd_launch.pool_service[0].command = 'printf "%s|%s" "$MOONCAKE_SSD_DIR" "$LATE"';
  const { pdLaunch } = render(preset, inputs);
  const command = attachPoolContainers(pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  const argv = run('docker() { printf "%s\\0" "$@"; }\n' + command, { MEMCACHE_CONFIG_DIR: "/cfg" }).split("\0");
  assert.equal(read("observed"), site);
  assert.ok(argv.includes(site + ":/nvme/mooncake_offload"));
  assert.equal(run(pdLaunch.steps.service[0].command, { LATE: "from shell" }), site + "|from shell");

  const reused = memcachePdPreset();
  reused.pd_launch.container = { reuse_host_prep: 'printf %s "$MOONCAKE_SSD_DIR"' };
  reused.pd_launch.pool_service = [{ id: "meta", host: "pd0", command: "true" }];
  assert.equal(run(render(reused, inputs).pdLaunch.steps.container.hosts[0].host_prep), site);
});

test("pool JSON and text preserve both site bindings and runtime values through a real shell", (t) => {
  const { run, read } = shellInTempDir(t);
  const preset = mooncakePreset();
  preset.pd_launch.pool_config = [
    { id: "json", path: "$MOONCAKE_CONFIG_PATH", content: {
      nested: [{ value: "100% $SITE_VALUE / $LATE_VALUE" }, true, 3], quote: "\"escaped\"",
    } },
    { id: "text", path: "$OUTPUT_TEXT_PATH", text: "site=$SITE_VALUE\nEOF\nruntime=$LATE_VALUE" },
  ];
  const site = "cost$5 %s 'a' \"b\" \\ `name` \nEOF\nend";
  const late = "$UNEXPANDED %d \"quote\" \\ line\n2";
  for (const bindLate of [false, true]) {
    const inputs = { "hosts.pd0.SITE_VALUE": site, MOONCAKE_CONFIG_PATH: "./pool.json", OUTPUT_TEXT_PATH: "./pool.conf" };
    if (bindLate) inputs["hosts.pd0.LATE_VALUE"] = late;
    const configs = render(preset, inputs).pdLaunch.steps.config;
    for (const { command } of configs) run(command, { LATE_VALUE: bindLate ? "ignored" : late });
    const visibleLate = bindLate ? late : "$LATE_VALUE";
    assert.deepEqual(JSON.parse(configs[0].file_content), { nested: [{ value: "100% " + site + " / " + visibleLate }, true, 3], quote: "\"escaped\"" });
    assert.equal(configs[1].file_content, "site=" + site + "\nEOF\nruntime=" + visibleLate);
    assert.deepEqual(JSON.parse(read("pool.json")), { nested: [{ value: "100% " + site + " / " + late }, true, 3], quote: "\"escaped\"" });
    assert.equal(read("pool.conf"), "site=" + site + "\nEOF\nruntime=" + late + "\n");
  }
});

test("pool config is written once and stops on an unset address", () => {
  const { pdLaunch, prefill } = render(mooncakePreset());
  const [config] = pdLaunch.steps.config;
  assert.deepEqual(config.hosts, ["pd0"]);
  assert.equal(config.default_path, "/etc/mooncake/mooncake.json");
  assert.ok(poolConfigView(config).description.includes(config.default_path));
  const [custom] = render(mooncakePreset(), { MOONCAKE_CONFIG_PATH: "/config/local.json" }).pdLaunch.steps.config;
  assert.equal(custom.default_path, undefined);
  assert.ok(poolConfigView(custom).description.includes("/config/local.json"));
  assert.match(config.command, /^set -eu\nexport MOONCAKE_CONFIG_PATH="\$\{MOONCAKE_CONFIG_PATH:-\/etc\/mooncake\/mooncake\.json\}"\n/);
  assert.match(config.command, /: "\$\{HOST_PD0:\?Set this value in the Endpoints panel or export it before pasting\}"\n/);
  // Workers on the same hosts inherit the default path in their own shell.
  assert.match(prefill.command, /export MOONCAKE_CONFIG_PATH="\$\{MOONCAKE_CONFIG_PATH:-\/etc\/mooncake\/mooncake\.json\}"\n/);
  assert.ok(config.command.includes('"${HOST_PD0}" > "${MOONCAKE_CONFIG_PATH}"'));
  const bound = render(mooncakePreset(), { HOST_PD0: "10.0.0.1" }).pdLaunch.steps.config[0].command;
  assert.doesNotMatch(bound, /:\?/);
  assert.match(bound, /"master_server_address": "10\.0\.0\.1:50088"/);
  const [service] = pdLaunch.steps.service;
  assert.equal(service.host, "pd0");
  assert.equal(service.command, "mooncake_master \\\n  --port 50088");
});

test("a Memcache preset maps its SSD device and writes INI files", () => {
  const preset = memcachePdPreset();
  preset.pd_launch.container = { devices: ["${SSD_DEVICE_PATH}:${SSD_DEVICE_PATH}"],
    volumes: ["${MEMCACHE_CONFIG_DIR}:${MEMCACHE_CONFIG_DIR}"], passthrough_env: ["MEMCACHE_CONFIG_DIR"] };
  preset.pd_launch.pool_config = [{ id: "meta", label: "mmc-meta.conf", path: "${MEMCACHE_CONFIG_DIR}/mmc-meta.conf", memcache_template: "mmc-meta.conf",
    text: "ock.mmc.meta_service_url = tcp://${HOST_PD0}:5000\n" }];
  preset.pd_launch.pool_service = [{ id: "metaservice", label: "MetaService", host: "pd0",
    command: 'export MMC_META_CONFIG_PATH="${MEMCACHE_CONFIG_DIR}/mmc-meta.conf"\npython -c "from memcache_hybrid import MetaService; MetaService.main()"' }];
  const { pdLaunch } = render(preset, { pool_mode: "new" });
  const command = attachPoolContainers(pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  assert.match(command, /--device "\$\{SSD_DEVICE_PATH\}":"\$\{SSD_DEVICE_PATH\}" \\\n/);
  assert.match(command, /-v "\$\{MEMCACHE_CONFIG_DIR\}":"\$\{MEMCACHE_CONFIG_DIR\}" \\\n/);
  assert.match(command, /--shm-size=128g \\\n/);
  assert.match(command, /: "\$\{MEMCACHE_CONFIG_DIR:\?[^\n]+\}"\n: "\$\{SSD_DEVICE_PATH:\?/);
  const [config] = pdLaunch.steps.config;
  assert.equal(config.path, "${MEMCACHE_CONFIG_DIR}/mmc-meta.conf");
  assert.match(config.command, /: "\$\{MEMCACHE_CONFIG_DIR:\?Set this value in the Endpoints panel or export it before pasting\}"\n/);
  assert.match(config.command, /mmc-meta\.conf \\\n  ock\.mmc\.meta_service_url=tcp:\/\/"\$\{HOST_PD0\}":5000/);
  assert.match(pdLaunch.steps.service[0].command, /python -c "from memcache_hybrid import MetaService; MetaService\.main\(\)"$/);
});

test("invalid pool steps name their field", () => {
  for (const [mutate, message] of [
    [(preset) => { preset.pd_launch.container = { shm_size: "100 GB" }; }, /container\.shm_size/],
    [(preset) => { preset.pd_launch.container = { passthrough_env: ["not a name"] }; }, /passthrough_env/],
    [(preset) => { preset.pd_launch.pool_config = [{ id: "x", path: "$X", content: {}, text: "a" }]; }, /exactly one of content or text/],
    [(preset) => { preset.pd_launch.pool_config = [{ id: "x", path: "/etc/x.json", content: {} }]; }, /names its environment variable/],
    [(preset) => { preset.pd_launch.pool_config = [{ id: "x", path: "$X", content: {}, roles: ["router"] }]; }, /unknown role/],
    [(preset) => { preset.pd_launch.hosts.push("spare"); Object.assign(preset.pd_launch.pool_config[0], { host: "spare", roles: ["decode"] }); }, /host does not serve/],
    [(preset) => { preset.pd_launch.pool_service = [{ id: "x", host: "nowhere", command: "true" }]; }, /undeclared host/],
    [(preset) => { preset.pd_launch.pool_service = [{ id: "x", host: "pd0", command: " " }]; }, /needs a command/],
    [(preset) => { preset.pd_launch.pool_config = [{ id: "Bad", path: "$X", content: {} }]; }, /lowercase id/],
    [(preset) => { preset.pd_launch.pool_config = [{ id: "master", path: "$X", content: {} }]; }, /duplicate pool step id/],
  ]) {
    const preset = mooncakePreset();
    mutate(preset);
    assert.throws(() => render(preset), message);
  }
});

test("co-located P/D share identical files and reject conflicting contents at the same path", () => {
  const preset = mooncakePreset();
  const [config] = preset.pd_launch.pool_config;
  config.roles = ["prefill"];
  const decode = { ...config, id: "decode-config", roles: ["decode"] };
  preset.pd_launch.pool_config.push(decode);
  assert.equal(render(preset).pdLaunch.steps.config.length, 1);
  decode.content = { preferred_segment: true };
  assert.throws(() => render(preset), /conflicting pool_config files on pd0/);
});
