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

export function buildMotorRouter({ motor, prefill, decode, layerwise, host, port, image }) {
  const seen = new Set();
  const argv = ["python3", "-m", "coord", "--host", host, "--port", String(port),
    "--dispatch-mode", layerwise ? "cdp" : "cpcd",
    ...prefill.flatMap((group) => ["--prefill", endpointGroup(group, seen)]),
    ...decode.flatMap((group) => ["--decode", endpointGroup(group, seen)])];
  // Quote the group separators, expanding both node and fixed pool host variables.
  const args = argv.slice(1).map((arg) => {
    if (!arg.includes(":")) return shellEnvValue(arg);
    const literal = arg.replace(/\$(?:[A-Z_][A-Z0-9_]*|\{[A-Z_][A-Z0-9_]*\})/g, "");
    return /^[0-9.:,;]+$/.test(literal) ? `"${arg}"` : shellEnvValue(arg);
  }).join(" ");
  return {
    label: motor.display_name, command: `python3 ${args}`, argv,
    ...(image && { dockerCommand: `docker run --rm --network host --entrypoint python3 ${shellQuote(image)} ${args}` }),
  };
}
