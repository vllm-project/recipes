/**
 * Cluster endpoints: lets users fill in real IPs/ports for the $VAR
 * placeholders that command-synthesis emits ($HEAD_IP, $PREFILL_HOST_IP,
 * PREFILL_NODE_1, …). Values persist in localStorage so a user fills
 * once per cluster and every recipe page substitutes their values into
 * commands, env exports, curl tests, and bench runs.
 *
 * Empty/unset fields stay as placeholders — the rendered command is still
 * valid shell (variables a user can later `export`).
 */

const STORAGE_KEY = "vllm-recipes:cluster-endpoints";
const variable = /\$(?:\{([A-Z_][A-Z0-9_]*)\}|([A-Z_][A-Z0-9_]*)(?![a-zA-Z0-9_]))/g;

/**
 * Detect $VAR placeholders in a piece of rendered text. Returns a deduped
 * list of { kind: "var", name, label } — `name` is the bare identifier the
 * panel stores values against; `label` is what we show on the input row.
 *
 * The router's --prefill / --decode endpoints use $PREFILL_NODE_N /
 * $DECODE_NODE_N, the same names the per-node commands consume — so one
 * regex covers every placeholder in the rendered output.
 */
export function detectPlaceholders(text) {
  if (!text) return [];
  const found = new Map();
  for (const [, braced, bare] of text.matchAll(variable)) {
    const name = braced ?? bare;
    if (!found.has(name)) {
      found.set(name, { kind: "var", name, label: `$${name}` });
    }
  }
  return [...found.values()];
}

/**
 * Detect placeholders across many strings (commands, env values, curl, bench).
 * Order is preserved by first appearance so the panel renders in the order
 * the user encounters them.
 */
export function detectPlaceholdersAll(...texts) {
  const seen = new Map();
  for (const t of texts) {
    for (const p of detectPlaceholders(t)) {
      if (!seen.has(p.name)) seen.set(p.name, p);
    }
  }
  return [...seen.values()];
}

// Bind a physical worker once even when it runs several services. Validate
// only declared host variables: the client can use that same host for routing.
export function pdHostEndpointError(variables, endpoints) {
  const assigned = new Map();
  for (const key of variables) {
    const value = endpoints[key];
    if (!value) continue;
    let address;
    try {
      // URL canonicalizes equivalent IPv4/IPv6 spellings and DNS case. A
      // host field is substituted into shell commands without a port.
      const hostname = value.replace(/\.$/, "");
      if (hostname.length <= 253 && hostname.split(".").every((label) => /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(label))) {
        address = new URL(`http://${hostname}`).hostname;
      } else if (/^[a-f0-9:.]+$/i.test(value)) address = new URL(`http://[${value}]`).hostname;
    } catch { /* Invalid IP literal. */ }
    if (!address) return `Enter a hostname or IP address for $${key}.`;
    if (assigned.has(address)) return `$${assigned.get(address)} and $${key} need different worker addresses.`;
    assigned.set(address, key);
  }
}

/**
 * Replace $VAR / NODE_N placeholders in `text` with values from `endpoints`
 * (a flat `{ name: value }` map keyed by the placeholder name without `$`).
 *
 * Empty/missing values are left untouched — the rendered output keeps the
 * placeholder so users still get a valid shell-variable form.
 */
export function substitute(text, endpoints) {
  if (!text || !endpoints) return text;
  return text.replace(variable, (match, braced, bare) => {
    const value = endpoints[braced ?? bare];
    return value == null || value === "" ? match : value;
  });
}

/**
 * Same as substitute() but for an env map ({ KEY: value }). Values are
 * passed through substitute(), keys are left alone.
 */
export function substituteEnv(env, endpoints) {
  if (!env) return env;
  const out = {};
  for (const [k, v] of Object.entries(env)) {
    out[k] = typeof v === "string" ? substitute(v, endpoints) : v;
  }
  return out;
}

export function loadEndpoints() {
  if (typeof window === "undefined") return {};
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

export function saveEndpoint(name, value) {
  if (typeof window === "undefined") return;
  try {
    const cur = loadEndpoints();
    if (value === undefined || value === null || value === "") {
      delete cur[name];
    } else {
      cur[name] = value;
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cur));
  } catch {}
}

export function clearEndpoints() {
  if (typeof window === "undefined") return;
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {}
}
