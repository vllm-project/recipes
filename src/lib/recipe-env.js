export function removeEnvKeys(env, keys) {
  for (const key of keys || []) delete env[key];
}

/** Apply one recipe layer to a command's environment. Names are case-sensitive. */
export function applyEnvLayer(env, layer, field = "env") {
  Object.assign(env, layer?.[field]);
  removeEnvKeys(env, layer?.remove_env);
  return env;
}

// Keys are most specific first; return blocks in application order. A block
// containing only removals refines the inherited configuration. An empty or
// otherwise configured block still replaces the less specific ones.
export function hardwareOverrideLayers(map, keys, inherited = []) {
  if (!map) return inherited;
  const refinements = [];
  for (const key of new Set(keys)) {
    const layer = key == null ? undefined : map[key];
    if (layer == null) continue;
    if (!layer.remove_env || Object.keys(layer).length !== 1) return [layer, ...refinements.reverse()];
    refinements.push(layer);
  }
  return [...inherited, ...refinements.reverse()];
}
