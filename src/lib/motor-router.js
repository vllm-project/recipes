import { shellEnvValue, shellQuote } from "./env-format.js";

// Only the active preset can opt in. A point can change the default; the
// supported set belongs to the preset and is shared by all its points.
export function ascendPdRouters(preset, hwProfile) {
  const selected = preset?.select?.pd_router;
  if (hwProfile?.brand !== "Huawei" || preset?.strategy !== "pd_cluster"
      || preset.select?.pd_connector !== "mooncake_ascend" || !["ascend", "motor"].includes(selected)) return [];
  const supported = preset.supported_pd_routers ?? [selected];
  if (!Array.isArray(supported) || !supported.includes(selected)
      || supported.some((key) => key !== "ascend" && key !== "motor")) return [];
  return [selected, ...supported.filter((key) => key !== selected)];
}

// A stale Motor link to a legacy Ascend preset should retain that preset's
// workers and transfer protocol, even if the link also names another connector.
export function fixedAscendTransfer(preset, hwProfile, requestedRouter) {
  if (!preset?.supported_pd_routers && preset?.select?.pd_router !== "motor" && requestedRouter !== "motor") return null;
  const routers = ascendPdRouters(preset, hwProfile);
  if (!routers.length) return null;
  return { router: routers.includes(requestedRouter) ? requestedRouter : routers[0], connector: "mooncake_ascend" };
}

export function isIPv4(address) {
  const parts = typeof address === "string" ? address.split(".") : [];
  return parts.length === 4 && parts.every((v) => /^(?:0|[1-9]\d{0,2})$/.test(v) && Number(v) <= 255);
}

// Resolve direct PD references against the active layout. Fixed pools have
// their own host namespace and resolve those references in poolRouter.
export function directCoordinatorBind(preset, layerwise, roles = preset.roles) {
  const bind = preset.coordinator?.bind ?? (layerwise ? "$ROUTER_HOST" : "0.0.0.0");
  if (isIPv4(bind)) {
    if (layerwise && (bind === "0.0.0.0" || (!preset.shared_node && bind.startsWith("127.")))) {
      throw new RangeError("coordinator.bind must be reachable from Decode for CDP");
    }
    return bind;
  }
  const ref = typeof bind === "string" && bind.replace(/^\$\{(\w+)\}$/, (_, name) => "$" + name);
  if (ref === "$ROUTER_HOST" || (preset.shared_node && ref === "$PD_WORKER_HOST")) return ref;
  const node = !preset.shared_node && /^\$(PREFILL|DECODE)_NODE_([1-9]\d*)$/.exec(ref);
  if (node) {
    const role = roles?.[node[1].toLowerCase()];
    const count = role?.instanceCount || role?.instances?.length || 1;
    if (role?.nodes == null || Number(node[2]) <= role.nodes * count) return ref;
  }
  throw new RangeError("coordinator.bind requires IPv4, $ROUTER_HOST or a host variable in this PD layout");
}

export function validateCoordinator(preset, hardware) {
  const options = preset.coordinator;
  if (!options) return;
  if (!ascendPdRouters(preset, hardware).includes("motor"))
    throw new RangeError("coordinator requires a Huawei PD preset that enables Motor");
  // Fixed pools resolve bind and reserve ports alongside their host layout.
  if (!preset.pd_launch) {
    directCoordinatorBind(preset, false);
    coordinatorPorts(preset);
  }
  const { startup_timeout } = options;
  if (startup_timeout !== undefined && (!Number.isSafeInteger(startup_timeout) || startup_timeout <= 0))
    throw new RangeError("coordinator.startup_timeout must be a positive integer in seconds");
}

// Use the same reservations for the authored layout and the final worker
// commands, which can inherit additional listeners from connector defaults.
export function coordinatorPorts(preset) {
  const config = preset.coordinator?.config;
  if (!config) return [];
  // Standalone Coordinator uses four workers by default. CPCD may disable
  // their callback listeners with base 0. CDP is checked after KV resolution.
  const base = config.inference_workers_config?.worker_metaserver_base_port ?? 12000;
  if (!Number.isInteger(base) || base < 0 || base > 65532)
    throw new RangeError("coordinator.config.worker_metaserver_base_port must leave room for four workers");
  const ports = [config.api_config?.coordinator_api_mgmt_port ?? 1026,
    config.api_config?.coordinator_obs_port ?? 1027,
    ...(base ? [base, base + 1, base + 2, base + 3] : [])];
  if (ports.some((port) => !Number.isInteger(port) || port < 1 || port > 65535))
    throw new RangeError("coordinator.config ports must be integers in 1..65535");
  if (new Set(ports).size !== ports.length || ports.includes(preset.router_port ?? 30000))
    throw new RangeError("coordinator.config ports conflict with each other or router_port");
  return ports;
}

// Store and lookup connectors can also set use_layerwise. Only the live
// Mooncake transfer determines whether Decode must call the router back.
export function motorLayerwise(config) {
  const extra = config?.kv_connector_extra_config;
  if (["MultiConnector", "AscendMultiConnector"].includes(config?.kv_connector)) {
    return extra?.connectors?.some(motorLayerwise) ?? false;
  }
  return config?.kv_connector === "MooncakeLayerwiseConnector"
    || (config?.kv_connector === "MooncakeConnectorV2" && String(extra?.use_layerwise).trim().toLowerCase() === "true");
}

// An instance can span hosts. Multiple HTTP ports on a host are DP ranks of
// that instance. Never merge two independent instances into one CLI flag.
function endpointGroup(endpoints, seen) {
  const byHost = new Map();
  for (const { host, port } of endpoints) {
    const address = `${host}:${port}`;
    if (seen.has(address)) throw new RangeError(`PD Motor: duplicate HTTP endpoint ${address}`);
    seen.add(address);
    if (!byHost.has(host)) byHost.set(host, []);
    byHost.get(host).push(port);
  }
  return [...byHost].map(([host, ports]) => `${host}:${ports.join(",")}`).join(";");
}

export function buildMotorRouter({ motor, prefill, decode, layerwise, host, port, image, coordinator = {} }) {
  const { startup_timeout, config } = coordinator;
  if (layerwise && config?.inference_workers_config?.worker_metaserver_base_port === 0)
    throw new RangeError("coordinator.config requires a nonzero worker_metaserver_base_port for CDP");
  const path = "./coord-ports.json";
  const dockerPath = "/etc/coord-ports.json";
  const seen = new Set();
  const argv = ["python3", "-m", "coord",
    ...(config ? ["--config", path] : []),
    ...(startup_timeout !== undefined ? ["--startup-timeout", String(startup_timeout)] : []),
    "--host", host, "--port", String(port),
    "--dispatch-mode", layerwise ? "cdp" : "cpcd",
    ...prefill.flatMap((group) => ["--prefill", endpointGroup(group, seen)]),
    ...decode.flatMap((group) => ["--decode", endpointGroup(group, seen)])];
  // Quote the group separators, expanding both node and fixed pool host variables.
  const args = argv.slice(1).map((arg) => {
    if (!arg.includes(":")) return shellEnvValue(arg);
    const literal = arg.replace(/\$(?:[A-Z_][A-Z0-9_]*|\{[A-Z_][A-Z0-9_]*\})/g, "");
    return /^[0-9.:,;]+$/.test(literal) ? `"${arg}"` : shellEnvValue(arg);
  });
  // Write the exact JSON before launching. In Docker, mount only that file
  // read-only, independent of the image's working directory.
  const prepare = config ? `cat > ${path} <<'JSON' &&\n${JSON.stringify(config, null, 2)}\nJSON\n` : "";
  const mount = config ? ` --volume "$(pwd)/coord-ports.json:${dockerPath}:ro"` : "";
  const dockerArgs = args.map((arg) => arg === path ? dockerPath : arg).join(" ");
  return {
    label: motor.display_name, command: `${prepare}python3 ${args.join(" ")}`, argv,
    ...(config && { config }),
    ...(image && { dockerCommand: `${prepare}docker run --rm --network host${mount} --entrypoint python3 ${shellQuote(image)} ${dockerArgs}` }),
  };
}
