import assert from "node:assert/strict";
import { test } from "node:test";
import { attachPoolContainers, renderAscendPoolLaunch, validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";
import { dockerMetaForDevices } from "../src/lib/command-synthesis.js";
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
  assert.equal(host.host_prep, 'mkdir -p "/data/nvme/mooncake_offload"');
  assert.ok(pdLaunch.inputs.some((input) => input.key === "hosts.pd0.MOONCAKE_SSD_DIR"));
  const command = attachPoolContainers(pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  assert.match(command, /^# Pooling adds the HCCN config and the local SSD directory\.\n/);
  assert.match(command, /--privileged --net=host \\\n  --shm-size=100g \\\n/);
  assert.match(command, /--device \/dev\/davinci1 /);
  assert.match(command, /-v \/etc\/hccn\.conf:\/etc\/hccn\.conf:ro \\\n/);
  assert.match(command, /-e MEMCACHE_CONFIG_DIR \\\n/);
  assert.match(command, /set -eu\n: "\$\{MEMCACHE_CONFIG_DIR:\?Set this value in the Endpoints panel or export it on the host before pasting\}"\n/);
  assert.doesNotMatch(command, /MOONCAKE_SSD_DIR:\?/);
  assert.match(command, /docker run -it --name "\$NAME" \\\n/);
  assert.match(command, /-it "\$IMAGE" bash$/);
  // Without a site value the variable stays for the pasting shell to supply.
  const unbound = attachPoolContainers(render(mooncakePreset()).pdLaunch, meta, dockerMetaForDevices).steps.container.hosts[0].command;
  assert.match(unbound, /-v "\$\{MOONCAKE_SSD_DIR\}":\/nvme\/mooncake_offload \\\n/);
  assert.equal(attachPoolContainers(undefined, meta, dockerMetaForDevices), undefined);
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

test("pool config is written once and stops on an unset address", () => {
  const { pdLaunch, prefill } = render(mooncakePreset());
  const [config] = pdLaunch.steps.config;
  assert.deepEqual(config.hosts, ["pd0"]);
  assert.match(config.command, /^set -eu\nexport MOONCAKE_CONFIG_PATH="\$\{MOONCAKE_CONFIG_PATH:-\/etc\/mooncake\/mooncake\.json\}"\n/);
  assert.match(config.command, /: "\$\{HOST_PD0:\?Set this value in the Endpoints panel or export it before pasting\}"\n/);
  // Workers on the same hosts inherit the default path in their own shell.
  assert.match(prefill.command, /export MOONCAKE_CONFIG_PATH="\$\{MOONCAKE_CONFIG_PATH:-\/etc\/mooncake\/mooncake\.json\}"\n/);
  assert.match(config.command, /cat > "\$\{MOONCAKE_CONFIG_PATH\}" <<EOF\n\{\n  "master_server_address": "\$\{HOST_PD0\}:50088",\n/);
  assert.match(config.command, /\nEOF$/);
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
