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

export function applyBuilderQueryUpdates(params, updates, recommended, currentStrategy, preserveDefaultVariant = false) {
  let layoutChanged = false;
  for (const [key, value] of Object.entries(updates)) {
    // A hardware's preferred variant can differ from the literal "default"
    // checkpoint. Keep an explicit choice of that checkpoint in shared links.
    const explicitVariant = key === "variant" && preserveDefaultVariant;
    const next = value && (explicitVariant || (value !== "default" && value !== recommended)) ? String(value) : null;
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

/**
 * The query that opens the builder on a preset (the Presets tab's "Use this
 * preset" link, and the Markdown's preset links). It is written the way the
 * builder writes its own address bar: `variant=default` stays implicit, so the
 * link proves a reload of that address bar keeps the preset too.
 * `scripts/test-preset-links.mjs` resolves it for every preset of every recipe.
 */
export function presetLinkQuery(key, preset, point = null) {
  const q = new URLSearchParams({ hardware: preset.hardware });
  const variant = preset.variants?.[0];
  if (variant && variant !== "default") q.set("variant", variant);
  if (preset.strategy) q.set("strategy", preset.strategy);
  // A multi_node_* strategy is offered only above one node: without a count,
  // a model that fits one node opens at 1 and the preset is dropped. Its own
  // `select.nodes` (the point's first), else 2; a higher GPU floor still grows.
  if (preset.strategy?.startsWith("multi_node_")) {
    // The point in effect: the linked one, else the default, else the first.
    const points = Object.entries(preset.points || {});
    const ptKey = point ?? (points.find(([, pt]) => pt.default) || points[0])?.[0];
    const pt = ptKey ? preset.points[ptKey] : null;
    q.set("nodes", String(pt?.select?.nodes ?? preset.select?.nodes ?? 2));
  }
  q.set("preset", key);
  if (point) q.set("point", point);
  return q.toString();
}
