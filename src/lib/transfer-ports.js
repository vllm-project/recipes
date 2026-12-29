// A listener range can conflict across roles, instances and protocols, but
// never across physical hosts. The legacy shared_node layout has no host ID.
export function hostPortReservation(host) {
  const bindings = [];
  const scope = host ?? "shared_node";
  return (label, start, count) => {
    const end = start + count - 1;
    if (!Number.isInteger(start) || start < 1 || end > 65535) {
      throw new RangeError(`PD ${scope}: ${label} ports must fit in 1..65535.`);
    }
    const other = bindings.find((entry) => entry.start <= end && start <= entry.end);
    if (other) {
      const fix = label === "decode HTTP" ? "Set roles.decode.args --port to a disjoint range." : "Set distinct ports for the two listeners.";
      throw new RangeError(`PD ${scope}: ${other.label} ports ${other.start}–${other.end} and ${label} ports ${start}–${end} overlap. ${fix}`);
    }
    bindings.push({ label, start, end });
  };
}

export function reserveInstancePorts(reserve, role, meta, { flags, config, env, port, local, architecture }) {
  const location = `${role}.instances[${meta.currentInstance}]`;
  reserve(`${location} HTTP`, port, local);
  reserveTransferPorts(config, location, { ...meta, architecture }, env, reserve, {
    devices: meta.devices, dp_start: 0, local_dp: meta.dpSize,
  });
  // Only a multi-port supervisor starts separate children. A frontend
  // owning all local DP engines uses IPC for their handshake.
  const controlPort = (flag) => {
    if (!flags.has(flag)) return;
    const value = flags.get(flag);
    if (!/^\d+$/.test(value) || Number(value) < 1 || Number(value) > 65535) {
      throw new RangeError(`PD ${meta.host}: ${location} ${flag} must be a port in 1..65535.`);
    }
    return Number(value);
  };
  const rpc = controlPort("--data-parallel-rpc-port");
  const supervisor = controlPort("--data-parallel-supervisor-port");
  if (local > 1) {
    if (rpc == null) throw new RangeError(`PD ${meta.host}: set --data-parallel-rpc-port for ${location} in the preset.`);
    reserve(`${location} DP RPC`, rpc, 1);
    reserve(`${location} DP supervisor`, supervisor ?? 9256, 1);
  }
}

// Reserve deterministic local listeners from the final worker config. A custom
// module takes precedence over the built-in connector with the same name.
export function reserveTransferPorts(config, role, meta, env, reserve, instance) {
  if (!config || config.kv_connector_module_path) return;
  const { kv_connector: name, kv_role: kvRole, kv_connector_extra_config: extra } = config;
  if (name === "MultiConnector") {
    if (Array.isArray(extra?.connectors)) {
      for (const child of extra.connectors) reserveTransferPorts(child, role, meta, env, reserve, instance);
    }
    return;
  }
  if (name === "NixlConnector") {
    reserve(`${role} NIXL side-channel`, Number(env.VLLM_NIXL_SIDE_CHANNEL_PORT ?? 5600), meta.dpSize);
    return;
  }
  if (name === "MooncakeConnector") {
    // Native vLLM starts one local bootstrap server on the sending side
    // unless the recipe supplies a separately managed bootstrap endpoint.
    if ((kvRole === "kv_producer" || kvRole === "kv_both") && extra?.bootstrap_server_address == null) {
      reserve(`${role} Mooncake bootstrap`, Number(env.VLLM_MOONCAKE_BOOTSTRAP_PORT ?? 8998), 1);
    }
    return;
  }

  // Ascend pull serves producer metadata at kv_port + world size, one
  // scheduler per DP rank. Layerwise push serves it on the consumer, which
  // also binds a completion port for every worker. V1/Hybrid producers
  // serve handshakes from their workers directly.
  const push = name === "MooncakePushConnector" || (name === "MooncakeConnectorV2" && extra?.use_layerwise);
  const pull = name === "MooncakePullConnector" || (name === "MooncakeConnectorV2" && !push);
  // Ascend's base scheduler requires exactly one transfer direction; a
  // MultiConnector child has its own KVTransferConfig, including its role.
  if ((pull || push) && kvRole !== "kv_producer" && kvRole !== "kv_consumer") {
    throw new RangeError(`PD ${meta.host ?? "shared_node"}: ${role} ${name} requires kv_role to be kv_producer or kv_consumer.`);
  }
  const pushConsumer = push && kvRole === "kv_consumer";
  const workerListener = pushConsumer || (kvRole === "kv_producer" && (name === "MooncakeHybridConnector" || name === "MooncakeConnectorV1"));
  const schedulerListener = pushConsumer || (pull && kvRole === "kv_producer");
  if (!workerListener && !schedulerListener) return;

  const base = Number(config.kv_port ?? 14579); // vLLM KVTransferConfig default
  if (!Number.isInteger(base) || base < 1 || base > 65535) {
    throw new RangeError(`PD ${meta.host ?? "shared_node"}: ${role} ${name} kv_port must be an integer in 1..65535.`);
  }
  const stride = meta.tp * meta.pp * meta.pcp;
  const workers = stride * meta.dpSize;
  if (!instance) {
    if (workerListener) reserve(`${role} ${name} worker`, base, workers);
    if (schedulerListener) reserve(`${role} ${name} scheduler`, base + workers, meta.dpSize);
    return;
  }

  // A split model-parallel world places a contiguous slice of worker ranks on
  // each host. Each DP replica owns one scheduler on its model rank zero.
  const localWorkers = instance.devices.length;
  const first = instance.dp_start * stride + (instance.node_rank ?? 0) * localWorkers;
  if (workerListener) reserve(`${role} ${name} worker`, base + first, localWorkers);
  if (schedulerListener) {
    // Dense engines reset compute DP to one but retain the serving DP index.
    const schedulerBase = base + (meta.architecture === "dense" ? stride : workers);
    for (let rank = instance.dp_start; rank < instance.dp_start + instance.local_dp; rank++) {
      const rankZero = rank * stride;
      if (first <= rankZero && rankZero < first + localWorkers)
        reserve(`${role} ${name} scheduler`, schedulerBase + rank, 1);
    }
  }
}
