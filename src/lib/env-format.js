// A self-reference passes the host value through without creating an empty
// variable when it is absent. Other references retain their usual expansion.
export function isEnvPassthrough(key, value) {
  return value === `$${key}` || value === `\${${key}}`;
}

// Wrap values containing shell-special chars in single quotes so the rendered
// command is paste-safe. Without this, JSON values like
// `{"cudagraph_mode":"FULL_AND_PIECEWISE"}` trigger brace expansion and get
// their double quotes stripped by bash.
// The renderer's own address placeholders. Inside a quoted value (a
// connector's JSON naming the router or this node) they are spliced out of the
// single quotes so bash still expands them; any other `$` stays literal.
const ADDRESS_NAME = "(?:ROUTER_HOST|ROUTER_PORT|HEAD_IP|PD_WORKER_HOST|(?:PREFILL|DECODE)_NODE_\\d+)";
const ENV_REFERENCE = /(\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*)/;

function quoteWithReferences(s, references) {
  if (!s) return "''";
  if (/^[A-Za-z0-9_./=:@,+%-]+$/.test(s)) return s;
  const quote = (x) => `'${x.replace(/'/g, "'\\''")}'`;
  return s.split(references)
    .map((part, i) => (i % 2 ? `"${part}"` : quote(part)))
    .filter((part) => part !== "''")
    .join("");
}

// Only expand additional address variables declared by the active deployment.
export function makeShellQuote(addresses = []) {
  const names = [ADDRESS_NAME, ...addresses.filter((name) => /^[A-Z_][A-Z0-9_]*$/.test(name))].join("|");
  const refs = new RegExp("(\\$(?:" + names + ")(?![A-Za-z0-9_])|\\$\\{(?:" + names + ")\\})");
  return (s) => {
    if (typeof s !== "string" || !s || /^\$[A-Z_][A-Z0-9_]*$/.test(s)) return s;
    return quoteWithReferences(s, refs);
  };
}

export const shellQuote = makeShellQuote();

// For env assignments, expand named references inside the value while keeping
// the result a single shell word. All other shell syntax stays quoted.
export function shellEnvValue(value) {
  return quoteWithReferences(String(value), ENV_REFERENCE);
}

function isJsonContainer(value) {
  if (typeof value !== "string" || !/^\s*(?:\{|\[)/.test(value)) return false;
  try {
    JSON.parse(value);
    return true;
  } catch {
    return false;
  }
}

export function shellEnvAssignment(key, value, quoteEnv = false) {
  if (isEnvPassthrough(key, value)) return key;
  if (quoteEnv) return `${key}=${shellEnvValue(value)}`;
  // Quote the original JSON text so its whitespace and double quotes survive the shell.
  return `${key}=${isJsonContainer(value) ? shellQuote(value) : value}`;
}

export function envToExports(env, quoteEnv = false) {
  return Object.entries(env || {})
    .map(([key, value]) => `export ${shellEnvAssignment(key, value, quoteEnv)}`)
    .join("\n");
}
