// Host paths every Ascend container needs. `/usr/local/Ascend/driver` goes in
// whole rather than as the `lib64` + `version.info` pair the older A2/A3
// guides use: 950-class drivers keep the HCCL topology descriptors under
// `driver/topo`, and without them `hcclCommInitRootInfoConfig` rejects the
// communicator with EI0014 before the first forward pass.
export const ASCEND_HOST_MOUNTS = [
  "/usr/local/Ascend/driver:/usr/local/Ascend/driver",
  "/etc/ascend_install.info:/etc/ascend_install.info",
  "/usr/local/dcmi:/usr/local/dcmi",
  "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi",
];

// Ascend has no `--gpus`-style flag: each NPU is its own `/dev/davinci<N>`
// node, and `davinci_manager` plus `hisi_hdc` carry device management and the
// host-device channel.
function ascendDeviceNodes(deviceCount, ids = Array.from({ length: deviceCount }, (_, i) => i)) {
  return [
    ...ids.map((id) => `/dev/davinci${id}`),
    "/dev/davinci_manager",
    "/dev/hisi_hdc",
  ];
}

// Four devices per line keeps a 16-NPU node readable without wrapping.
export function ascendDockerFlags(deviceCount, ids, mounts = ASCEND_HOST_MOUNTS) {
  const devices = ascendDeviceNodes(deviceCount, ids).map((node) => `--device ${node}`);
  const lines = [];
  for (let i = 0; i < devices.length; i += 4) {
    lines.push(devices.slice(i, i + 4).join(" "));
  }
  lines.push(...mounts.map((mount) => `-v ${mount}`));
  return lines.join(" \\\n  ");
}

export function ascendDockerArgv(deviceCount, ids) {
  const argv = [];
  for (const node of ascendDeviceNodes(deviceCount, ids)) argv.push("--device", node);
  for (const mount of ASCEND_HOST_MOUNTS) argv.push("-v", mount);
  return argv;
}
