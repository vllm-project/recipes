// Write a page's query string in place.
//
// Next.js wires the native History API into its router, so useSearchParams /
// usePathname readers re-render after this exactly as they do after
// router.replace. router.replace also asks the server for the route's RSC
// payload on every call, even for a statically generated page that ignores
// its query: on a recipe page that was ~80 KB per builder click, all of it
// discarded. Use this for client-only state such as builder or filter
// selections; keep router.push/replace for real navigation.
export function replaceQuery(qs) {
  const url = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
  window.history.replaceState(window.history.state, "", url);
}

// Preparing a new pool is an explicit choice for one deployment.
export function changesPoolSelection(query, updates, selection) {
  return ["preset", "point", "hardware", "variant", "strategy", "kv_offload"].some((key) =>
    Object.hasOwn(updates, key) && (updates[key] || null) !== (query.get(key) ?? selection[key] ?? null));
}

// The recommended strategy can change with a preset's node count, so a
// named preset link includes its strategy. Baseline opts out of presets.
export function applyRecipeQueryUpdates(query, updates, currentStrategy, recommended) {
  for (const [key, value] of Object.entries(updates)) {
    if (value && value !== "default" && value !== recommended) query.set(key, value);
    else query.delete(key);
  }
  const preset = query.get("preset");
  if (preset && preset !== "baseline" && !query.has("strategy")) {
    const strategy = updates.strategy || currentStrategy;
    if (strategy) query.set("strategy", strategy);
  }
  return query.toString();
}
