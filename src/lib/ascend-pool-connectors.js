import { reserveTransferPorts } from "./transfer-ports.js";

const liveNames = new Set(["MooncakeConnectorV1", "MooncakeConnectorV2", "MooncakeHybridConnector"]);
export const layerwisePush = "MooncakeConnectorV2 (push)";
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const validPort = (value) => (Number.isInteger(value) || (typeof value === "string" && /^\d+$/.test(value)))
  && Number(value) > 0 && Number(value) <= 65535;
const validLookup = (value) => Number.isSafeInteger(value) ? value >= 0
  : typeof value === "string" && /^[A-Za-z0-9_.-]+$/.test(value);
const roleName = (role) => role === "prefill" ? "kv_producer" : "kv_consumer";

function invalid(instance, message) {
  throw new RangeError(`pd_launch: ${instance.id} --kv-transfer-config: ${message}`);
}

// Preserve complete, authored MultiConnector trees. The legacy shorthand supplies
// only the live connector; its missing topology and Store child are synthesized.
export function poolConnector(backend, role, inst, input, topology, protocols, storeWorkers) {
  const expected = roleName(role);
  const complete = input?.kv_connector === "MultiConnector";
  let lives = 0, stores = 0, liveBase;
  const children = complete ? input : {
    kv_connector: "MultiConnector", kv_role: expected, kv_connector_extra_config: { connectors: [input, {
      kv_connector: "AscendStoreConnector", kv_role: expected, kv_connector_extra_config: {
        backend, ...(backend === "memcache" && { use_layerwise: false }),
      },
    }] },
  };

  function visit(config) {
    if (!isObject(config) || typeof config.kv_connector !== "string" || !config.kv_connector.trim())
      invalid(inst, "each connector must have a name");
    if (config.kv_role !== expected) invalid(inst, `${config.kv_connector} requires kv_role=${expected}`);
    if (config.kv_connector_extra_config != null && !isObject(config.kv_connector_extra_config))
      invalid(inst, `${config.kv_connector} extra_config must be an object`);
    const extra = config.kv_connector_extra_config || {};
    if (config.kv_connector === "MultiConnector") {
      if (!Array.isArray(extra.connectors) || !extra.connectors.length) invalid(inst, "MultiConnector requires children");
      const priorLives = lives;
      const connectors = extra.connectors.map(visit);
      const sameBase = lives > priorLives && config.kv_port != null && Number(config.kv_port) === Number(liveBase);
      return { ...config, ...(inst.kv_port != null && sameBase && { kv_port: inst.kv_port }),
        kv_connector_extra_config: { ...extra, connectors } };
    }
    if (liveNames.has(config.kv_connector)) {
      lives++;
      liveBase = config.kv_port;
      const name = config.kv_connector;
      const protocol = name === "MooncakeConnectorV2" && extra.use_layerwise ? layerwisePush : name;
      if (protocols?.size && !protocols.has(protocol)) invalid(inst, "live transfer protocol differs from other pool engines");
      protocols?.add(protocol);
      if (topology.prefill.pcp > 1 && name !== "MooncakeConnectorV2" && (topology.prefill.pp > 1 || topology.decode.pp > 1))
        invalid(inst, name + " does not support PP with PCP");
      if (name === "MooncakeHybridConnector" && (topology.prefill.dcp > 1 || topology.decode.dcp > 1))
        invalid(inst, name + " does not support DCP");
      const port = inst.kv_port ?? config.kv_port;
      if (port != null && !validPort(port)) invalid(inst, "invalid live kv_port");
      const result = { ...config, ...(port != null && { kv_port: port }) };
      const updated = { ...extra };
      const requiresLayout = name !== "MooncakeConnectorV2";
      if (requiresLayout && (topology.decode.pp !== 1 || topology.prefill.tp < topology.decode.tp))
        invalid(inst, name + " requires Decode PP1 and Prefill TP >= Decode TP");
      for (const [lane, meta] of Object.entries(topology)) {
        const dims = { dp_size: meta.dpSize, tp_size: meta.tp };
        if (meta.pp !== 1 || extra[lane]?.pp_size != null) dims.pp_size = meta.pp;
        if (extra[lane]?.pcp_size != null) dims.pcp_size = meta.pcp;
        if (extra[lane]?.dcp_size != null) dims.dcp_size = meta.dcp;
        for (const [key, val] of Object.entries(dims)) {
          const authored = extra[lane]?.[key];
          if (complete && requiresLayout && authored == null && (key === "dp_size" || key === "tp_size" || (key === "pp_size" && val !== 1)))
            invalid(inst, `${name} requires the declared ${lane}.${key}`);
          if (authored != null && authored !== val && authored !== `{${lane}_${key}}`) invalid(inst, `conflicting ${lane}.${key}`);
        }
        if (!complete) updated[lane] = { ...extra[lane], ...dims };
      }
      if (!complete) result.kv_connector_extra_config = updated;
      return result;
    }
    if (config.kv_connector === "AscendStoreConnector") {
      stores++;
      if (extra.backend !== backend) invalid(inst, `Store backend must be ${backend}`);
      if (extra.use_layerwise != null && typeof extra.use_layerwise !== "boolean")
        invalid(inst, "Store use_layerwise must be boolean");
      const lookup = inst.lookup_id ?? extra.lookup_rpc_port ?? extra.mooncake_rpc_port;
      if (lookup != null && !validLookup(lookup)) invalid(inst, "invalid Store lookup_id");
      return { ...config, kv_connector_extra_config: { ...extra,
        ...(inst.lookup_id != null && { lookup_rpc_port: inst.lookup_id }) } };
    }
    return config;
  }
  const result = visit(children);
  if (lives !== 1 || stores > 1) invalid(inst, "requires exactly one live Mooncake transfer connector and at most one AscendStoreConnector");
  if (!stores && inst.lookup_id != null) invalid(inst, "lookup_id requires an AscendStoreConnector");
  if (stores) storeWorkers?.add(inst.id);
  return result;
}

export function reservePoolConnector(config, inst, meta, env, reservePort, reserveLookup) {
  reserveTransferPorts(config, inst.id, meta, env, (label, first, count) => {
    if (!Number.isInteger(first) || first < 1 || !Number.isInteger(count) || count < 1 || first + count - 1 > 65535)
      invalid(inst, `${label} listener range is outside 1..65535`);
    for (let port = first; port < first + count; port++) reservePort(port, label);
  }, inst);

  const stride = meta.tp * meta.pp * meta.pcp;
  const first = inst.dp_start * stride + (inst.node_rank ?? 0) * inst.devices.length;
  function reserveStore(node) {
    const extra = node.kv_connector_extra_config || {};
    if (node.kv_connector === "MultiConnector") return extra.connectors.forEach(reserveStore);
    // AscendStore starts its lookup server only on model-parallel rank 0,
    // and layerwise transfers do not open that lookup socket at all.
    if (node.kv_connector !== "AscendStoreConnector" || extra.use_layerwise || node.kv_connector_module_path) return;
    const lookup = extra.lookup_rpc_port ?? extra.mooncake_rpc_port ?? 0;
    const path = String(env.VLLM_RPC_BASE_PATH ?? (env.TMPDIR || env.TEMP || env.TMP || "/tmp"));
    const directory = (path.startsWith("/") ? "/" : "") + path.split("/").filter((part) => part && part !== ".").join("/");
    for (let rank = inst.dp_start; rank < inst.dp_start + inst.local_dp; rank++) {
      if (first <= rank * stride && rank * stride < first + inst.devices.length)
        reserveLookup([directory, String(lookup), rank], inst.id + ".lookup_id");
    }
  }
  reserveStore(config);
}
