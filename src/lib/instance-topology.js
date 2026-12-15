// vLLM's multiprocess executor distributes whole DP replicas evenly across
// hosts, or splits each replica across the same number of hosts. A physical
// host cannot contain the tail of one replica and the head of the next.
export function resolveInstanceTopology({ dp = 1, pp = 1, pcp = 1, tp = 1, nodes, devicesPerNode, architecture }) {
  if (![dp, pp, pcp, tp, nodes, devicesPerNode].every((n) => Number.isSafeInteger(n) && n > 0)) {
    throw new RangeError("Instance topology: DP, PP, PCP, TP, nodes and devices per node must be positive integers.");
  }
  const devicesPerReplica = pp * pcp * tp;
  const worldSize = dp * devicesPerReplica;
  if (!Number.isSafeInteger(worldSize) || worldSize > nodes * devicesPerNode) {
    throw new RangeError(`Instance topology: DP ${dp} × PP ${pp} × PCP ${pcp} × TP ${tp} exceeds the capacity of ${nodes} node(s) with ${devicesPerNode} devices each.`);
  }
  const devicesPerNodeUsed = worldSize / nodes;
  const dpLocal = Math.max(1, dp / nodes);
  const nodesPerReplica = Math.max(1, nodes / dp);
  if (![devicesPerNodeUsed, dpLocal, nodesPerReplica].every(Number.isInteger)) {
    throw new RangeError("Instance topology: DP replicas and their PP × PCP × TP ranks must fit evenly across the selected nodes.");
  }
  // vLLM treats each dense DP rank as an independent engine, resetting its
  // DP/node ranks. Multiple such engines cannot share one MP rendezvous.
  if (architecture === "dense" && dp > 1 && nodesPerReplica > 1) {
    throw new RangeError("Instance topology: a dense DP replica spanning hosts requires its own independent MP service.");
  }
  return { dp, pp, pcp, tp, dpLocal, nodesPerReplica, devicesPerReplica, devicesPerNodeUsed };
}

export function formatInstanceTopology({ dp, pp, pcp, tp }) {
  return `DP=${dp} · PP=${pp} · PCP=${pcp} · TP=${tp}`;
}

// DCP reuses existing ranks and does not increase the instance world size.
export function supportsDcpSize({ tp, pcp }, dcp) {
  if (!Number.isSafeInteger(dcp) || dcp < 1) return false;
  return pcp === 1 ? tp % dcp === 0 : dcp === 1 || dcp === pcp || dcp === tp * pcp;
}

const VISIBILITY_KEYS = {
  Huawei: ["ASCEND_RT_VISIBLE_DEVICES"],
  NVIDIA: ["CUDA_VISIBLE_DEVICES"],
  AMD: ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"],
};

// MP consumes the first devicesPerNodeUsed entries of the ordered visible
// set. A host-supplied mask can only be resolved when the command runs.
export function validateInstanceDeviceMask(env, brand, devicesPerNodeUsed, prefix = "Instance topology") {
  for (const key of VISIBILITY_KEYS[brand] || []) {
    const value = env[key];
    if (value == null || String(value).includes("$")) continue;
    const ids = String(value).split(",").slice(0, devicesPerNodeUsed).map((id) => id.trim());
    if (new Set(ids).size !== devicesPerNodeUsed || ids.some((id) => !id || id === "-1")) {
      throw new RangeError(`${prefix}: ${key} must expose at least ${devicesPerNodeUsed} distinct devices on each node.`);
    }
  }
}

// Numeric --device-ids index the ordered visible set; each local DP process
// receives a slice of that list. UUID resolution needs a runtime inventory.
export function validateInstanceDeviceIds(raw, env, brand, capacity, topology, orderedRoleDevices, prefix) {
  const ids = String(raw ?? "").split(",").map((s) => s.trim());
  if (!ids.every((id) => /^\d+$/.test(id))) {
    throw new RangeError(`${prefix}: --device-ids requires literal device indices in a structured layout. Use the platform visibility environment for runtime IDs or UUIDs.`);
  }
  const indices = ids.map(Number);
  const needed = topology.devicesPerNodeUsed;
  if (indices.length < needed || new Set(indices).size !== indices.length || indices.some((i) => !Number.isSafeInteger(i) || i >= capacity)) {
    throw new RangeError(`${prefix}: --device-ids must supply at least ${needed} distinct device indices within the node's ${capacity}-device allocation.`);
  }
  if (orderedRoleDevices && indices.slice(0, needed).some((id, i) => id !== i)) {
    throw new RangeError(`${prefix}: --device-ids conflicts with the role's ordered device list; select devices in the role configuration.`);
  }
  for (const key of VISIBILITY_KEYS[brand] || []) {
    if (env[key] == null || String(env[key]).includes("$")) continue;
    const visible = String(env[key]).split(",").map((id) => id.trim());
    const selected = indices.map((i) => visible[i]);
    if (selected.some((id) => !id || id === "-1") || new Set(selected).size !== selected.length) {
      throw new RangeError(`${prefix}: --device-ids does not select distinct available devices from ${key}.`);
    }
  }
}
