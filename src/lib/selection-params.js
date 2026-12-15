// The builder's URL params. A shared page URL and its `.md` / `.json` twin
// carry the same query string.
export const SELECTION_PARAMS = [
  "hardware", "variant", "strategy", "nodes", "features", "fmode", "advanced",
  "preset", "point", "frontend", "kv_offload", "kv_instances", "kv_instance", "dcp",
  "prefill_nodes", "decode_nodes", "prefill_mode", "decode_mode", "prefill_rank", "decode_rank",
  "prefill_instance", "decode_instance", "pd_router", "pd_connector", "pd_transport", "pool_mode", "task",
];

export function pdInstanceIndex(value, count) {
  if (!count) return undefined;
  const index = Number(value);
  return Number.isSafeInteger(index) ? Math.min(count - 1, Math.max(0, index)) : 0;
}

const layoutKeys = new Set(["hardware", "variant", "strategy", "preset", "point"]);

export function applyBuilderQueryUpdates(params, updates, recommended, currentStrategy) {
  let layoutChanged = false;
  for (const [key, value] of Object.entries(updates)) {
    const next = value && value !== "default" && value !== recommended ? String(value) : null;
    if (layoutKeys.has(key) && params.get(key) !== next) layoutChanged = true;
    if (next === null) params.delete(key);
    else params.set(key, next);
  }
  // The recommended strategy can change with a preset's node count.
  // Pin it for named presets, leaving the baseline free to use its default.
  const preset = params.get("preset");
  if (preset && preset !== "baseline" && !params.has("strategy")) {
    const strategy = updates.strategy || currentStrategy;
    if (strategy) params.set("strategy", strategy);
  }
  // Both indices are local to this layout. Switching between equivalent
  // instances in the same role keeps the node rank for comparison.
  if (layoutChanged) {
    for (const role of ["prefill", "decode"]) {
      params.delete(`${role}_instance`);
      params.delete(`${role}_rank`);
    }
  }
  return layoutChanged;
}
