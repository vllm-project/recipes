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

// Exact Ascend overrides name resources, never arbitrary Docker flags, paths
// or mount modes. Only emit known entries, including in unvalidated previews.
export const ASCEND_EXTRA_DEVICES = ["/dev/loop0"];
export const ASCEND_EXTRA_VOLUMES = [
  "/etc/hccn.conf", "/etc/hccl_rootinfo.json", "/etc/hixlep", "/lib/route.conf",
  "/usr/local/Ascend/firmware", "/usr/local/sbin", "/usr/lib64", "/lib64", "/var/log/npu",
];

export function supportsAscendUb(hwId) {
  return hwId === "ascend_950dt" || hwId === "ascend_950dt_8x";
}

export function ascendDockerOptions(hwId, override) {
  const selected = (allowed, values) => allowed.filter((path) => Array.isArray(values) && values.includes(path));
  return {
    npuHardwareId: hwId,
    ascendUb: supportsAscendUb(hwId) && override?.docker_ub === true,
    ascendDevices: selected(ASCEND_EXTRA_DEVICES, override?.docker_devices),
    ascendVolumes: selected(ASCEND_EXTRA_VOLUMES, override?.docker_volumes),
    ascendPdVolumes: selected(ASCEND_EXTRA_VOLUMES, override?.docker_pd_volumes),
    ascendMemlock: override?.docker_memlock === "unlimited",
  };
}

// The 8-device 950 profiles need UB device access even when the deployment
// discovers its own topology. A single 950PR has no such prerequisite.
function hasUbDevices({ npuHardwareId, ascendUb }) {
  return ascendUb || supportsAscendUb(npuHardwareId) || npuHardwareId === "ascend_950pr_8x";
}

function isAtlasServer(id) {
  return id?.startsWith("ascend_910b") || id === "ascend_910c";
}

export function ascendDeviceNodes(meta) {
  const { npuDeviceCount, npuDeviceIds, npuHardwareId, ascendDevices = [] } = meta;
  const ids = npuDeviceIds ?? Array.from({ length: npuDeviceCount }, (_, i) => i);
  const svm = isAtlasServer(npuHardwareId) || npuHardwareId === "ascend_310p3";
  return [
    ...ids.map((id) => "/dev/davinci" + id),
    "/dev/davinci_manager",
    ...(svm ? ["/dev/devmm_svm"] : []),
    "/dev/hisi_hdc",
    ...(hasUbDevices(meta) ? ["/dev/ummu", "/dev/uburma"] : []),
    ...ascendDevices,
  ];
}

export function ascendHostMounts(meta) {
  const { npuHardwareId, ascendUb, ascendPd, ascendVolumes = [], ascendPdVolumes = [] } = meta;
  const paths = new Set(ascendVolumes);
  if (hasUbDevices(meta) || npuHardwareId === "ascend_950pr") paths.add("/usr/local/sbin");
  if (hasUbDevices(meta)) paths.add("/usr/bin/urma_admin");
  // The full set of topology files is opt-in. Some endpoints deliberately
  // omit hccl_rootinfo.json and use automatic resource discovery.
  if (ascendUb) {
    paths.add("/etc/hccl_rootinfo.json");
    paths.add("/etc/hixlep");
    paths.add("/lib/route.conf");
  }
  if (ascendPd) {
    if (isAtlasServer(npuHardwareId)) paths.add("/etc/hccn.conf");
    for (const path of ascendPdVolumes) paths.add(path);
  }
  const volumes = Array.from(paths, (path) => path === "/var/log/npu"
    ? "/var/log/npu:/usr/slog"
    : path + ":" + path + ":ro");
  return [...ASCEND_HOST_MOUNTS, ...volumes];
}

function needsMemlock(meta) {
  return meta.ascendMemlock || (meta.ascendPd && hasUbDevices(meta));
}

// Four devices per line keeps a 16-NPU node readable without wrapping.
export function ascendDockerFlags(meta, mounts = ascendHostMounts(meta)) {
  const devices = ascendDeviceNodes(meta).map((node) => `--device ${node}`);
  const lines = [];
  for (let i = 0; i < devices.length; i += 4) {
    lines.push(devices.slice(i, i + 4).join(" "));
  }
  lines.push(...mounts.map((mount) => `-v ${mount}`));
  if (needsMemlock(meta)) lines.push("--ulimit memlock=-1:-1");
  return lines.join(" \\\n  ");
}

export function ascendDockerArgv(meta) {
  const argv = [];
  for (const node of ascendDeviceNodes(meta)) argv.push("--device", node);
  for (const mount of ascendHostMounts(meta)) argv.push("-v", mount);
  if (needsMemlock(meta)) argv.push("--ulimit", "memlock=-1:-1");
  return argv;
}
