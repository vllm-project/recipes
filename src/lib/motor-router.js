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
  return config?.kv_connector === "MooncakeLayerwiseConnector"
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

export function buildMotorRouter({ motor, prefill, decode, layerwise, host, port = "$ROUTER_PORT", image, coordinator = {} }) {
  const { startup_timeout, config } = coordinator;
  const bind = host ?? coordinator.bind ?? (layerwise ? "$ROUTER_HOST" : "0.0.0.0");
  const address = bind.replace(/^\$\{(\w+)\}$/, (_, name) => "$" + name);
  if (layerwise && address === "0.0.0.0") throw new RangeError("CDP requires a Coordinator address reachable from Decode");
  if (layerwise && config?.inference_workers_config?.worker_metaserver_base_port === 0)
    throw new RangeError("coordinator.config requires a nonzero worker_metaserver_base_port for CDP");
  const path = "./coord-ports.json";
  const dockerPath = "/etc/coord-ports.json";
  const argv = ["python3", "-m", "coord",
    ...(config ? ["--config", path] : []),
    ...(startup_timeout ? ["--startup-timeout", String(startup_timeout)] : []),
    "--host", address, "--port", String(port),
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
