import { IncompatibleDecodeTp, IncompatiblePdNodeCount, MAX_NODES } from "./command-synthesis.js";

// Probe only on a stepper action. Keep the peer pool fixed and use the same
// renderer as the builder so resize-dependent TP and connector checks apply.
export function stepPdNodes(pools, role, direction, minNodes, render) {
  const pool = pools[role];
  if (direction !== 1 && direction !== -1) return pool.nodes;
  for (let nodes = pool.nodes + direction; nodes >= minNodes && nodes <= MAX_NODES; nodes += direction) {
    try {
      render({ ...pools, [role]: { ...pool, nodes, rank: 0 } });
      return nodes;
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
    }
  }
  return pool.nodes;
}

// Only an interactive Ascend PCP selection can substitute a Decode mode. The
// strict renderer checks the final connector and the actual TP at each pool size.
function selectDecodeMode(pools, options, render) {
  if (!options) return { pools, result: render(pools) };
  const { modes, defaultMode, nodesFor, listModes } = options;
  const requested = pools.decode.parallelism;
  const available = new Set();
  let selected, widthError;
  for (const mode of new Set([requested, defaultMode, ...modes])) {
    if (mode !== requested && !modes.includes(mode)) continue;
    const candidate = mode === requested ? pools
      : { ...pools, decode: { ...pools.decode, parallelism: mode, nodes: nodesFor(mode) } };
    try {
      const result = render(candidate);
      selected ??= { pools: candidate, result };
      available.add(mode);
      if (!listModes) break; // A shared link only needs its first usable mode.
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      if (mode === requested) {
        if (!(error instanceof IncompatibleDecodeTp)) throw error;
        widthError = error;
      }
    }
  }
  // The requested mode was tried first. If no alternative worked, preserve its error.
  if (!selected) throw widthError;
  return {
    ...selected,
    modes: modes.filter((mode) => available.has(mode)),
    reason: widthError && "incompatible with MooncakeHybridConnector because Decode TP exceeds Prefill TP",
  };
}

// A reader can override either pool's size. Retry only the role whose
// placement failed, at most once per role, leaving strict builds untouched.
export function selectPdDecode(pools, options, render, canRestoreNodes) {
  const restored = {};
  for (;;) {
    try {
      return { ...selectDecodeMode(pools, options, render), restored };
    } catch (error) {
      if (!(error instanceof IncompatiblePdNodeCount) || !canRestoreNodes?.(error.role) || restored[error.role]) throw error;
      const { role, authoredNodes } = error;
      const pool = pools[role];
      restored[role] = error.message;
      pools = { ...pools, [role]: { ...pool, nodes: authoredNodes, rank: Math.min(pool.rank ?? 0, authoredNodes - 1) } };
    }
  }
}
