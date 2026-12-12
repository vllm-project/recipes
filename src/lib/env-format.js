import { shellQuote } from "./shell-quote.js";

// A self-reference passes the host value through without creating an empty
// variable when it is absent. Other references retain their usual expansion.
export function isEnvPassthrough(key, value) {
  return value === `$${key}` || value === `\${${key}}`;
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

export function shellEnvAssignment(key, value) {
  if (isEnvPassthrough(key, value)) return key;
  // Quote the original JSON text so its whitespace and double quotes survive the shell.
  return `${key}=${isJsonContainer(value) ? shellQuote(value) : value}`;
}

export function envToExports(env) {
  return Object.entries(env || {}).map(([key, value]) => `export ${shellEnvAssignment(key, value)}`).join("\n");
}
