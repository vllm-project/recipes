// The builder's URL params. A shared page URL and its `.md` / `.json` twin
// carry the same query string.
export const SELECTION_PARAMS = [
  "hardware", "variant", "strategy", "nodes", "features", "fmode", "advanced",
  "preset", "point", "frontend", "kv_offload", "kv_instances", "kv_instance", "dcp",
  "prefill_nodes", "decode_nodes", "prefill_mode", "decode_mode", "prefill_rank", "decode_rank",
  "prefill_instance", "decode_instance", "pd_router", "pd_connector", "pd_transport", "task",
];

export function pdInstanceIndex(value, count) {
  if (!count) return undefined;
  const index = Number(value);
  return Number.isSafeInteger(index) ? Math.min(count - 1, Math.max(0, index)) : 0;
}
