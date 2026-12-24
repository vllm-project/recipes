// Host paths every Ascend container needs. `/usr/local/Ascend/driver` goes in
// whole rather than as the `lib64` + `version.info` pair the older A2/A3
// guides use: 950-class drivers keep the HCCL topology descriptors under
// `driver/topo`, and without them `hcclCommInitRootInfoConfig` rejects the
// communicator with EI0014 before the first forward pass.
const ASCEND_HOST_PATHS = [
  "/usr/local/Ascend/driver",
  "/etc/ascend_install.info",
  "/usr/local/dcmi",
  "/usr/local/bin/npu-smi",
];

// Each value becomes one literal path in both shell and argv. Share the
// syntax with the schema because previews can bypass schema validation.
export const ASCEND_DOCKER_PATH = /^(?:\/(?!\.{1,2}(?:\/|$))[\w.@%+=,-]+)+\/?$/;

// A conflicting bind is invalid recipe data, even when a PD layout can fall back.
export class AscendMountConflictError extends Error {}

function dockerPaths(values) {
  if (!Array.isArray(values)) return [];
  return values.filter((path) => typeof path === "string" && ASCEND_DOCKER_PATH.test(path))
    .map((path) => path.replace(/\/$/, ""));
}

export function supportsAscendUb(hwId) {
  return hwId === "ascend_950dt" || hwId === "ascend_950dt_8x";
}

export function ascendDockerOptions(hwId, override) {
  return {
    npuHardwareId: hwId,
    ascendUb: supportsAscendUb(hwId) && override?.docker_ub === true,
    ascendDevices: dockerPaths(override?.docker_devices),
    ascendVolumes: dockerPaths(override?.docker_volumes),
    ascendPdVolumes: dockerPaths(override?.docker_pd_volumes),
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
  const nodes = new Set([
    ...ids.map((id) => "/dev/davinci" + id),
    "/dev/davinci_manager",
    ...(svm ? ["/dev/devmm_svm"] : []),
    "/dev/hisi_hdc",
    ...(hasUbDevices(meta) ? ["/dev/ummu", "/dev/uburma"] : []),
  ]);
  // Model-wide extras must respect a PD role's physical NPU assignment.
  for (const path of ascendDevices) {
    if (!npuDeviceIds || !/^\/dev\/davinci\d+$/.test(path)) nodes.add(path);
  }
  return [...nodes];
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
  if (paths.has("/var/log/npu") && paths.has("/usr/slog"))
    throw new AscendMountConflictError("Conflicting Ascend mounts for /usr/slog from /var/log/npu and /usr/slog");
  const volumes = ASCEND_HOST_PATHS.map((path) => path + ":" + path);
  for (const path of paths) {
    if (ASCEND_HOST_PATHS.includes(path)) continue;
    volumes.push(path === "/var/log/npu" ? "/var/log/npu:/usr/slog" : path + ":" + path + ":ro");
  }
  return volumes;
}

// Docker accepts only one bind per destination. Preserve the original
// spelling for output and compare static paths without trailing slashes.
export function ascendMountTable(context) {
  const mounts = new Map();
  const trim = (path) => path.replace(/\/+$/, "") || "/";
  function add(volume, origin) {
    // Keep shell variable references together, including ${VAR:-} defaults.
    const parts = volume.match(/(?:\$\{[^}]*\}|[^:])+/g);
    const [rawSource, destination = rawSource, mode = "rw"] = parts;
    const source = rawSource.startsWith("/") && !rawSource.includes("$") ? trim(rawSource) : rawSource;
    const key = trim(destination);
    const options = mode.split(",").sort().join(",");
    const prior = mounts.get(key);
    if (prior && (prior.source !== source || prior.options !== options))
      throw new AscendMountConflictError(`${context}: conflicting mounts for ${destination}: ${prior.origin} (${prior.volume}) and ${origin} (${volume})`);
    if (prior) return false;
    mounts.set(key, { source, options, origin, volume });
    return true;
  }
  return { add, volumes: () => Array.from(mounts.values(), ({ volume }) => volume) };
}

// Hardware mounts are already in the device flags. Emit a local checkpoint
// or *_CONFIG_PATH only when it adds a new binding.
export function ascendWorkerMounts(meta, cacheMount, files) {
  const { add } = ascendMountTable("Ascend worker");
  for (const volume of ascendHostMounts(meta)) add(volume, "hardware");
  add(cacheMount, "model cache");
  return files.filter((volume) => add(volume, "model or config"));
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
