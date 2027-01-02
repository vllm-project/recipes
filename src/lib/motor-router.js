import { shellEnvValue, shellQuote } from "./env-format.js";

// Keep legacy presets unrestricted, except when an old Motor link needs
// to fall back to the preset's original router and connector.
export function fixedAscendTransfer(preset, hwProfile, requested) {
  const { pd_router: router, pd_connector: connector } = preset?.select ?? {};
  if (hwProfile?.brand !== "Huawei" || preset?.strategy !== "pd_cluster" || connector !== "mooncake_ascend") return null;
  const supported = preset.supported_pd_routers;
  if (!supported && router !== "motor" && !(router === "ascend" && requested === "motor")) return null;
  const routers = [router, ...(supported || []).filter((r) => r !== router)];
  return { routers, router: routers.includes(requested) ? requested : router, connector };
}

// Store and lookup connectors can also set use_layerwise. Only the live
// Mooncake transfer determines whether Decode must call the router back.
export function motorLayerwise(config) {
  const extra = config?.kv_connector_extra_config;
  if (["MultiConnector", "AscendMultiConnector"].includes(config?.kv_connector)) {
    return extra?.connectors?.some(motorLayerwise) ?? false;
  }
  return ["MooncakeLayerwiseConnector", "MooncakePushConnector"].includes(config?.kv_connector)
    || (config?.kv_connector === "MooncakeConnectorV2" && String(extra?.use_layerwise).trim().toLowerCase() === "true");
}

// An instance can span hosts. Multiple HTTP ports on a host are DP ranks of
// that instance. Never merge two independent instances into one CLI flag.
function endpointGroup(endpoints) {
  const byHost = new Map();
  for (const { host, port } of endpoints) {
    if (!byHost.has(host)) byHost.set(host, []);
    byHost.get(host).push(port);
  }
  return [...byHost].map(([host, ports]) => `${host}:${ports.join(",")}`).join(";");
}

export function isIPv4(value) {
  const parts = value.split(".");
  return parts.length === 4 && parts.every((v) => /^(?:0|[1-9]\d{0,2})$/.test(v) && Number(v) <= 255);
}

export function motorBind(bind, hosts) {
  const address = bind.replace(/^\$\{(\w+)\}$/, (_, name) => "$" + name);
  if (!hosts.includes(address) && !isIPv4(address))
    throw new RangeError(`PD Motor: coordinator.bind "${bind}" must be an IPv4 address or a host variable for this deployment`);
  return address;
}

export function buildMotorRouter({ motor, prefill, decode, layerwise, host, port = "$ROUTER_PORT", image, coordinator = {} }) {
  const { startup_timeout, config } = coordinator;
  if (layerwise && host === "0.0.0.0") throw new RangeError("PD Motor: CDP requires a Coordinator address reachable from Decode");
  if (layerwise && config?.inference_workers_config?.worker_metaserver_base_port === 0)
    throw new RangeError("PD Motor: coordinator.config requires a nonzero worker_metaserver_base_port for CDP");
  const path = "./coord-ports.json";
  const dockerPath = "/etc/coord-ports.json";
  const argv = ["python3", "-m", "coord",
    ...(config ? ["--config", path] : []),
    ...(startup_timeout ? ["--startup-timeout", String(startup_timeout)] : []),
    "--host", host, "--port", String(port),
    "--dispatch-mode", layerwise ? "cdp" : "cpcd",
    ...prefill.flatMap((group) => ["--prefill", endpointGroup(group)]),
    ...decode.flatMap((group) => ["--decode", endpointGroup(group)])];
  // Quote the group separators, expanding both node and fixed pool host variables.
  const args = argv.slice(1).map((arg, i) => ["--prefill", "--decode"].includes(argv[i]) ? '"' + arg + '"' : shellEnvValue(arg));
  const prepare = config ? `cat > ${path} <<'JSON' &&\n${JSON.stringify(config, null, 2)}\nJSON\n` : "";
  const mount = config ? ` --volume "$(pwd)/coord-ports.json:${dockerPath}:ro"` : "";
  const dockerArgs = args.map((arg) => arg === path ? dockerPath : arg).join(" ");
  return {
    label: motor.display_name, command: `${prepare}python3 ${args.join(" ")}`, argv,
    ...(config && { config }),
    ...(image && { dockerCommand: `${prepare}docker run --rm --network host${mount} --entrypoint python3 ${shellQuote(image)} ${dockerArgs}` }),
  };
}
