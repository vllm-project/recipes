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
