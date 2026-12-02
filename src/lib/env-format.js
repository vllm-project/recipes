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
const ADDRESS_PLACEHOLDER = /(\$(?:ROUTER_HOST|ROUTER_PORT|HEAD_IP|PD_WORKER_HOST|(?:PREFILL|DECODE)_NODE_\d+)(?![A-Za-z0-9_]))/;

export function shellQuote(s) {
  if (typeof s !== "string" || s.length === 0) return s;
  // Bare $VAR references must stay unquoted so bash expands them at runtime.
  if (/^\$[A-Z_][A-Z0-9_]*$/.test(s)) return s;
  if (/^[A-Za-z0-9_./=:@,+%-]+$/.test(s)) return s;
  const quote = (x) => `'${x.replace(/'/g, "'\\''")}'`;
  return s.split(ADDRESS_PLACEHOLDER)
    .map((part, i) => (i % 2 ? `"${part}"` : quote(part)))
    .filter((part) => part !== "''")
    .join("");
}

// A standalone recipe variable (e.g. $NIC_NAME) expands as one shell word,
// even in Docker's "-e KEY=value". JSON and other data retain their quoting.
export function shellEnvValue(value) {
  const text = String(value);
  if (/^\$[A-Z_][A-Z0-9_]*$/.test(text)) return `"${text}"`;
  return shellQuote(text) || "''";
}

export function envToExports(env, quoteEnv = false) {
  return Object.entries(env || {}).map(([key, value]) =>
    isEnvPassthrough(key, value)
      ? `export ${key}`
      : `export ${key}=${quoteEnv ? shellEnvValue(value) : value}`
  ).join("\n");
}
