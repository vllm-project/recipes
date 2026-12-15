// Host paths every Ascend container needs. `/usr/local/Ascend/driver` goes in
// whole rather than as the `lib64` + `version.info` pair the older A2/A3
// guides use: 950-class drivers keep the HCCL topology descriptors under
// `driver/topo`, and without them `hcclCommInitRootInfoConfig` rejects the
// communicator with EI0014 before the first forward pass.
const ASCEND_HOST_MOUNTS = [
  "/usr/local/Ascend/driver:/usr/local/Ascend/driver",
  "/etc/ascend_install.info:/etc/ascend_install.info",
  "/usr/local/dcmi:/usr/local/dcmi",
  "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi",
];

// The 950DT deployment consumes the platform's UB topology and host tools.
// Keep these host bindings fixed and read-only for opted-in variants.
const ASCEND_UB_MOUNTS = [
  "/etc/hccl_rootinfo.json", "/etc/hixlep", "/usr/local/sbin", "/usr/bin/urma_admin", "/lib/route.conf",
].map((path) => `${path}:${path}:ro`);

export function supportsAscendUb(hwId) {
  return hwId === "ascend_950dt" || hwId === "ascend_950dt_8x";
}

// Ascend has no `--gpus`-style flag: each NPU is its own `/dev/davinci<N>`
// node, and `davinci_manager` plus `hisi_hdc` carry device management and the
// host-device channel.
export function ascendDeviceNodes(deviceCount, ub, ids = Array.from({ length: deviceCount }, (_, i) => i)) {
  return [
    ...ids.map((id) => `/dev/davinci${id}`),
    "/dev/davinci_manager",
    "/dev/hisi_hdc",
    ...(ub ? ["/dev/ummu", "/dev/uburma"] : []),
  ];
}

// Four devices per line keeps a 16-NPU node readable without wrapping.
export function ascendDockerFlags(deviceCount, ub, ids, mounts = ascendHostMounts(ub)) {
  const devices = ascendDeviceNodes(deviceCount, ub, ids).map((node) => `--device ${node}`);
  const lines = [];
  for (let i = 0; i < devices.length; i += 4) {
    lines.push(devices.slice(i, i + 4).join(" "));
  }
  lines.push(...mounts.map((mount) => `-v ${mount}`));
  return lines.join(" \\\n  ");
}

export function ascendHostMounts(ub) {
  return ub ? [...ASCEND_HOST_MOUNTS, ...ASCEND_UB_MOUNTS] : ASCEND_HOST_MOUNTS;
}

export function ascendDockerArgv(deviceCount, ub, ids) {
  const argv = [];
  for (const node of ascendDeviceNodes(deviceCount, ub, ids)) argv.push("--device", node);
  for (const mount of ascendHostMounts(ub)) argv.push("-v", mount);
  return argv;
}
