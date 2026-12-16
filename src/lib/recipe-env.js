export function removeEnvKeys(env, keys) {
  for (const key of keys || []) delete env[key];
}

/** Apply one recipe layer to a command's environment. Names are case-sensitive. */
export function applyEnvLayer(env, layer, field = "env") {
  Object.assign(env, layer?.[field]);
  removeEnvKeys(env, layer?.remove_env);
  return env;
}
