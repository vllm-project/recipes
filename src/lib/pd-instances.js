// Instance deltas tune equivalent servers. Ranks, device layout and bindings
// are generated from the shared role topology; an arbitrary replacement here
// would leave the proxy and peer connectors describing a different deployment.
const layoutFlags = new Set([
  "-tp", "-pp", "-pcp", "-dcp", "-dp", "-dpl", "-dpn", "-dpr", "-dph", "-dpe", "-dpm", "-dpa",
  "-n", "-r", "-ep", "-asc", "--nnodes", "--node-rank", "--master-addr", "--headless",
  "--tensor-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size",
  "--decode-context-parallel-size", "--dcp-comm-backend", "--enable-expert-parallel",
  "--distributed-executor-backend", "--api-server-count", "--host", "--uds",
  "--model", "--served-model-name", "--block-size", "--kv-cache-dtype", "--dtype",
  "--kv-transfer-config", "--parallel-config", "--model-config", "--config", "-c",
  "--no-enable-expert-parallel",
]);
const layoutEnv = new Set([
  "ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "VLLM_HOST_IP", "HCCL_IF_IP",
  "VLLM_PP_LAYER_PARTITION", "MASTER_ADDR", "WORLD_SIZE", "RANK", "LOCAL_RANK",
]);
const connectorLayout = new Set(["kv_connector", "kv_role", "engine_id"]);
const peerLayout = new Set(["tp_size", "dp_size", "pp_size", "pcp_size", "dcp_size", "pp_layer_partition"]);
const object = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const pdRoles = ["prefill", "decode"];

export const pdHostVariable = (host) => "HOST_" + host.toUpperCase();

// Either key opts in. An incomplete mapping must never silently become a
// dedicated-host deployment or allocate a whole node to an instance.
export function hasInstancePlacement(roles) {
  return pdRoles.some((role) => {
    const list = roles?.[role]?.instances;
    return Array.isArray(list) && list.some((i) => i?.host !== undefined || i?.devices !== undefined);
  });
}

// Resolve the effective preset (including point overrides) once, independently
// of which instance the page is showing. A device ID is local to its host.
export function validateInstancePlacement(preset, gpuCount) {
  if (!hasInstancePlacement(preset?.roles)) return null;
  const fail = (message) => { throw new RangeError("PD placement: " + message); };
  if (preset.shared_node || preset.pd_launch) fail("instances with host and devices cannot use shared_node or pd_launch.");
  const hosts = new Map();
  // Keep node assignments separate from service-level flags and engine IDs.
  // Each service currently contributes one node, in instance order.
  const nodes = { prefill: [], decode: [] };
  let deviceCount = 0;
  for (const role of pdRoles) {
    const cfg = preset.roles[role];
    if (!Array.isArray(cfg?.instances) || !cfg.instances.length) fail(`${role}.instances must list every instance, including a single worker.`);
    if (cfg.devices !== undefined) fail(`set devices on each ${role} instance, not on the role.`);
    if (cfg.nodes !== undefined && cfg.nodes !== 1) fail(`${role}.nodes must be 1 for an instance with a host.`);
    for (const [index, instance] of cfg.instances.entries()) {
      const { host, devices } = instance ?? {};
      const label = `${role}.instances[${index}]`;
      if (typeof host !== "string" || !/^[a-z][a-z0-9_]*$/.test(host)) fail(`${label}.host must be a lowercase host ID starting with a letter.`);
      if (!Array.isArray(devices) || !devices.length) fail(`${host} ${label}.devices must be a non-empty list.`);
      if (devices.length !== cfg.instances[0].devices.length) fail(`${host} ${label}: instances of the same role must have equal device counts.`);
      if (!hosts.has(host)) hosts.set(host, new Map());
      const used = hosts.get(host);
      for (const id of devices) {
        if (!Number.isSafeInteger(id) || id < 0 || (gpuCount != null && id >= gpuCount)) fail(`${host} ${label}: invalid device ID ${id}.`);
        if (used.has(id)) fail(`${host}: device ${id} overlaps between ${used.get(id)} and ${label}.`);
        used.set(id, label);
      }
      nodes[role].push({ host, devices });
      deviceCount += devices.length;
    }
  }
  const ids = [...hosts.keys()];
  const instanceCount = nodes.prefill.length + nodes.decode.length;
  return { hosts: ids, hostVariables: ids.map(pdHostVariable), instanceCount, deviceCount, nodes };
}

function connectorEditErrors(edit, path) {
  if (!object(edit)) return [`${path}: expected a connector edit object`];
  const errors = [];
  for (const [key, value] of Object.entries(edit)) {
    if (connectorLayout.has(key)) {
      errors.push(`${path}.${key}: set engine_id on the instance and connector topology on the role`);
    } else if (/^[A-Z][A-Za-z0-9]*Connector[A-Za-z0-9]*$/.test(key)) {
      errors.push(...connectorEditErrors(value, `${path}.${key}`));
    } else if (key === "kv_connector_extra_config") {
      if (!object(value) || Object.hasOwn(value, "connectors")) {
        errors.push(`${path}.${key}: cannot replace the role's connectors`);
        continue;
      }
      for (const role of ["prefill", "decode"]) {
        if (!Object.hasOwn(value, role)) continue;
        if (!object(value[role]) || Object.keys(value[role]).some((axis) => peerLayout.has(axis))) {
          errors.push(`${path}.${key}.${role}: set peer topology on the role`);
        }
      }
    }
  }
  return errors;
}

export function validatePdInstanceDelta(delta) {
  if (!object(delta)) return ["expected an instance object"];
  const errors = [];
  if (delta.engine_id !== undefined && (typeof delta.engine_id !== "string" || !delta.engine_id.trim())) {
    errors.push("engine_id must be a non-empty string");
  }
  const restricted = (token) => {
    const key = String(token).split(/[.=]/, 1)[0].replaceAll("_", "-");
    // Independent local groups can bind their own control ports.
    const port = key === "--data-parallel-rpc-port" || (delta.host != null && key === "--data-parallel-supervisor-port");
    return layoutFlags.has(key) || (/^--(?:no-)?data-parallel-/.test(key) && !port);
  };
  const topologyEnv = (key) => layoutEnv.has(key) || /^VLLM_DP_/.test(key);
  for (const field of ["args", "remove_args", "remove_env"]) {
    if (delta[field] === undefined) continue;
    if (!Array.isArray(delta[field]) || delta[field].some((token) => typeof token !== "string")) {
      errors.push(`${field}: expected an array of strings`);
      continue;
    }
    const isRestricted = field === "remove_env" ? topologyEnv : restricted;
    for (const token of delta[field]) {
      if (isRestricted(token)) errors.push(`${field}: ${token} is owned by the role topology or transfer configuration`);
    }
  }
  for (const key of Object.keys(delta.env || {})) {
    if (topologyEnv(key)) errors.push(`env.${key}: set device, rank and host topology on the role`);
  }
  for (const [flag, edit] of Object.entries(delta.json_args || {})) {
    if (flag.replaceAll("_", "-") === "--kv-transfer-config") {
      errors.push(...connectorEditErrors(edit, `json_args.${flag}`));
    } else if (restricted(flag)) {
      errors.push(`json_args.${flag}: set topology on the role`);
    }
  }
  return errors;
}

// A flat physical host index preserves the existing endpoint variables even
// when a role contains several separately ranked vLLM instances.
export function pdNodeHost(role, meta, node) {
  if (meta?.host) return "$" + pdHostVariable(meta.host);
  const offset = meta?.currentInstance ? meta.currentInstance * meta.nodes : 0;
  return `$${role.toUpperCase()}_NODE_${offset + node + 1}`;
}

// Only the current role's NODE_1 is relative to the instance. Retain braces
// so concatenations such as `${DECODE_NODE_1}suffix` expand the right name.
const roleHostRefs = /\$(?:\{((?:PREFILL|DECODE)_NODE_\d+)\}|((?:PREFILL|DECODE)_NODE_\d+)\b)/g;

export function pdInstanceHostValue(value, role, host, placement) {
  if (typeof value !== "string" || !value.includes("$")) return value;
  return value.replace(roleHostRefs, (ref, braced, bare) => {
    const [lane, , n] = (braced || bare).toLowerCase().split("_");
    if (lane === role && n === "1") return braced ? "${" + host.slice(1) + "}" : host;
    if (!placement) return ref;
    const node = placement.nodes[lane][Number(n) - 1];
    if (!node) throw new RangeError(`PD ${role}: unknown instance host ${ref}.`);
    const name = pdHostVariable(node.host);
    return braced ? "${" + name + "}" : "$" + name;
  });
}

export function setPdInstanceEngineId(config, role, meta) {
  const location = `PD ${role}.instances[${meta.currentInstance}]`;
  if (!config) throw new RangeError(`${location}: missing --kv-transfer-config.`);
  config.engine_id = meta.engineId;
  if (config.kv_connector !== "MultiConnector") return;
  const children = config.kv_connector_extra_config?.connectors;
  if (!Array.isArray(children) || !children.length) throw new RangeError(`${location}: MultiConnector requires its child connectors.`);
  for (const child of children) {
    if (!object(child)) throw new RangeError(`${location}: MultiConnector requires a configuration object for each child.`);
    if (!Object.hasOwn(child, "engine_id")) continue;
    if (child.engine_id !== meta.engineId) throw new RangeError(`${location}: ${child.kv_connector} child engine_id conflicts with the instance engine_id.`);
    // vLLM passes the inherited ID as a constructor keyword. Leave it only
    // on the parent so v0.32 doesn't receive the same keyword twice.
    delete child.engine_id;
  }
}

// Read the final config after all preset edits and connector composition.
// MultiConnector gives each child the top-level ID unless the child sets
// one explicitly. Ports on the container and the transfer child are separate.
export function recordPdInstanceTransfer(config, role, meta, peers, engineIds) {
  const location = meta.instanceCount ? `${role}.instances[${meta.currentInstance}]` : role;
  const fail = (message) => { throw new RangeError(`PD ${location}: ${message}`); };
  const transfer = config?.kv_connector === "MultiConnector" ? config.kv_connector_extra_config?.connectors?.[0] : config;
  const kvRole = role === "prefill" ? "kv_producer" : "kv_consumer";
  if (!/^Mooncake.*Connector(?:V\d+)?$/.test(transfer?.kv_connector) || transfer.kv_role !== kvRole) {
    fail(`expected a Mooncake transfer connector with kv_role=${kvRole}.`);
  }
  for (const entry of (config === transfer ? [config] : [config, transfer])) {
    const port = Number(entry.kv_port);
    if (entry.kv_port !== undefined && (!/^\d+$/.test(String(entry.kv_port)) || !Number.isInteger(port) || port < 1 || port > 65535)) {
      fail("kv_port must be in 1..65535.");
    }
  }
  for (const [peer, peerMeta] of Object.entries(peers)) {
    const layout = transfer.kv_connector_extra_config?.[peer];
    if (layout && (layout.dp_size !== peerMeta.dpSize || layout.tp_size !== peerMeta.tp || (layout.pp_size ?? 1) !== peerMeta.pp)) {
      fail(`connector ${peer} layout must match its per-instance topology.`);
    }
  }
  const engineId = transfer.engine_id ?? config.engine_id;
  if (engineId != null) {
    if (engineIds.has(engineId)) fail(`duplicate engine_id "${engineId}" also used by ${engineIds.get(engineId)}.`);
    engineIds.set(engineId, location);
  }
  // V2 push and pull reverse the listening side. The proxy can route to
  // any worker, so mixing them in a placement is not a compatible pairing.
  if (meta.host && transfer.kv_connector === "MooncakeConnectorV2" && transfer.kv_connector_extra_config?.use_layerwise) {
    return "MooncakeConnectorV2 (push)";
  }
  return transfer.kv_connector;
}

// Independent instance lists currently target the Ascend proxy's explicit
// backend lists and Mooncake transfer. URL and UI selections use the same pair.
export function pdInstanceTransfer(roles) {
  return roles?.prefill?.instances || roles?.decode?.instances
    ? { router: "ascend", connector: "mooncake_ascend" }
    : null;
}
