// Single-user reference benchmarks: `benchmarks:` entries in a recipe YAML.
//
// Each entry records one number — decode tokens per second per user at
// concurrency 1 (`tps_per_user` = 1000 / mean TPOT in ms) — measured with a
// fixed protocol (taxonomy `benchmark_protocols`) on one complete builder
// configuration. Concurrency 1 removes batching from the measurement, so once
// hardware, checkpoint, strategy, features and flags are fixed the number is
// a property of the command: the next contributor who changes the recipe can
// tell whether their change is faster, and by how much.
//
// Identity is the rendered command, not the pills. An entry names its
// configuration as builder URL params (`config`, the page's share query) and
// carries `command_fingerprint`, a hash of the serve command(s) that config
// rendered when it was measured. The build re-renders `config` and compares:
//   - same fingerprint → the entry is current and the builder shows it whenever
//     the reader's selection renders that same command;
//   - different fingerprint → the command changed since the measurement (a
//     recipe edit, a renderer change), so the number no longer describes it:
//     the entry stays in the history as `stale`, and the recipe needs a new
//     measurement to show a number again.
//
// Pure functions, shared by the build (validation + JSON API), the recipe
// page (server) and the command builder (client).

import { resolveSelection } from "./recipe-render.js";

// ── Fingerprint ─────────────────────────────────────────────────────────────

// FNV-1a 64-bit over a UTF-8 string, as 16 hex digits. Not cryptographic: it
// only has to tell two commands apart, identically in Node and the browser.
export function fnv1a64(text) {
  const bytes = new TextEncoder().encode(text);
  let h = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (const b of bytes) {
    h ^= BigInt(b);
    h = (h * prime) & mask;
  }
  return h.toString(16).padStart(16, "0");
}

// What the benchmark depends on, gathered from a rendering (the JSON API
// shape): every argv / env in it (head, workers, PD roles, Mooncake
// instances, companions), plus hardware and node count. Docker wrappers,
// install steps, image tags and display text are left out — they describe how
// to start the same server, not a different one.
function collectServingInputs(node, path, out) {
  if (Array.isArray(node)) {
    node.forEach((v, i) => collectServingInputs(v, `${path}[${i}]`, out));
    return;
  }
  if (!node || typeof node !== "object") return;
  for (const key of Object.keys(node).sort()) {
    if (key.startsWith("docker") || key === "install" || key === "dependencies") continue;
    const value = node[key];
    const at = path ? `${path}.${key}` : key;
    if (/argvs?$/.test(key) && Array.isArray(value)) out.push([at, value]);
    else if (/(^|_)envs?$/.test(key) && value && typeof value === "object") {
      out.push([at, Array.isArray(value) ? value : Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)))]);
    } else if (value && typeof value === "object") collectServingInputs(value, at, out);
  }
}

export function commandFingerprint(rendering) {
  if (!rendering) return null;
  const inputs = [];
  collectServingInputs(rendering, "", inputs);
  if (!inputs.length) return null;
  const payload = JSON.stringify({ hardware: rendering.hardware ?? null, nodes: rendering.node_count ?? null, inputs });
  return fnv1a64(payload).slice(0, 12);
}

// ── Config ↔ query ──────────────────────────────────────────────────────────

// `config` is either the share query string ("hardware=h200&variant=fp8&…")
// or a map of the same params; list values (features, advanced) may be YAML
// lists. Returns URLSearchParams.
export function configQuery(config) {
  if (typeof config === "string") return new URLSearchParams(config.replace(/^.*\?/, "").replace(/#.*$/, ""));
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(config || {})) {
    if (v == null) continue;
    if (Array.isArray(v)) q.set(k, v.join(","));
    else if (typeof v === "object") q.set(k, Object.entries(v).map(([a, b]) => `${a}:${b}`).join(","));
    else q.set(k, String(v));
  }
  return q;
}

// Params that only pick which node / instance tab is on screen.
const VIEW_ONLY_PARAMS = new Set(["kv_instance", "prefill_rank", "decode_rank", "prefill_instance", "decode_instance"]);

// The canonical `config` map for a selection: the params that change what
// runs, as a stable, readable YAML map (used by the "copy entry" stub).
export function configFromQuery(query) {
  const q = query instanceof URLSearchParams ? query : new URLSearchParams(query);
  const out = {};
  for (const [k, v] of q.entries()) {
    if (VIEW_ONLY_PARAMS.has(k) || v === "") continue;
    out[k] = (k === "features" || k === "advanced") ? v.split(",").filter(Boolean)
      : /^\d+$/.test(v) && k !== "hardware" && k !== "variant" ? Number(v) : v;
  }
  return out;
}

// ── Protocols ───────────────────────────────────────────────────────────────

export function benchmarkProtocols(taxonomy) {
  return taxonomy?.benchmark_protocols || {};
}

export function defaultProtocolId(taxonomy) {
  const protocols = benchmarkProtocols(taxonomy);
  return Object.keys(protocols).find((k) => protocols[k].default) || Object.keys(protocols)[0] || null;
}

// The exact `vllm bench serve` line a protocol prescribes, for a model served
// at host:port. Protocol args come from the taxonomy, so every contributor
// runs the same workload.
export function protocolBenchCommand(protocol, { modelId, host = "localhost", port = 8000, servedModelName } = {}) {
  if (!protocol) return null;
  const parts = [
    ["--model", modelId],
    ...(servedModelName ? [["--served-model-name", servedModelName]] : []),
    ["--host", host],
    ["--port", String(port)],
  ];
  const args = protocol.args || [];
  const lines = [...parts.map((p) => p.join(" "))];
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    const next = args[i + 1];
    if (a.startsWith("--") && next != null && !next.startsWith("--")) { lines.push(`${a} ${quoteArg(next)}`); i++; }
    else lines.push(a);
  }
  lines.push("--save-result --result-dir ./bench-results");
  return ["vllm bench serve", ...lines.map((l) => `  ${l}`)].join(" \\\n");
}

function quoteArg(v) {
  return /^[A-Za-z0-9_./:=,@+-]+$/.test(v) ? v : `'${String(v).replace(/'/g, "'\\''")}'`;
}

const isoDate = (d) => (d instanceof Date ? d.toISOString().slice(0, 10) : d == null ? null : String(d));

// ── Resolution ──────────────────────────────────────────────────────────────

// Render one entry's config and compare with its recorded fingerprint.
// Returns { selection, fingerprint, stale, adjusted, error }.
export function resolveBenchmarkEntry(recipe, entry, strategies, taxonomy) {
  let resolved;
  try {
    resolved = resolveSelection(recipe, configQuery(entry.config), strategies, taxonomy);
  } catch (e) {
    return { selection: null, fingerprint: null, stale: true, adjusted: [], error: e.message };
  }
  const fingerprint = commandFingerprint(resolved?.rendering);
  return {
    selection: resolved?.selection || null,
    fingerprint,
    stale: !fingerprint || fingerprint !== entry.command_fingerprint,
    adjusted: resolved?.selection?.adjusted || [],
    error: fingerprint ? null : "the configuration does not render a command",
  };
}

// Every entry, resolved, with its rank and its improvement over the entries
// it competes with: same hardware + same protocol, current entries only.
//   rank:          1 = fastest current entry on that hardware + protocol
//   vs_best_other: % over the fastest OTHER current configuration there
//   vs_previous:   % over the latest earlier entry measured on the same
//                  config (usually a stale one — the command it improved on)
export function resolveBenchmarks(recipe, strategies, taxonomy) {
  const protocols = benchmarkProtocols(taxonomy);
  const list = (recipe.benchmarks || []).map((entry, index) => {
    const r = resolveBenchmarkEntry(recipe, entry, strategies, taxonomy);
    return {
      index,
      ...entry,
      date: isoDate(entry.date),
      config_query: configQuery(entry.config).toString(),
      protocol_label: protocols[entry.protocol]?.label || entry.protocol,
      hardware: r.selection?.hardware ?? configQuery(entry.config).get("hardware"),
      current_fingerprint: r.fingerprint,
      stale: r.stale,
      adjusted: r.adjusted,
      error: r.error,
    };
  });
  const groupKey = (b) => `${b.hardware}|${b.protocol}`;
  const pct = (a, b) => (b > 0 ? Math.round(((a - b) / b) * 1000) / 10 : null);
  for (const b of list) {
    const peers = list.filter((o) => !o.stale && groupKey(o) === groupKey(b));
    const sorted = [...peers].sort((x, y) => y.tps_per_user - x.tps_per_user);
    b.rank = b.stale ? null : sorted.findIndex((o) => o.index === b.index) + 1;
    b.peers = peers.length;
    const others = sorted.filter((o) => o.index !== b.index && o.config_query !== b.config_query);
    b.vs_best_other = !b.stale && others.length ? pct(b.tps_per_user, others[0].tps_per_user) : null;
    const earlier = list.filter((o) => o.index !== b.index && o.protocol === b.protocol
      && o.config_query === b.config_query && String(o.date) < String(b.date))
      .sort((x, y) => String(y.date).localeCompare(String(x.date)));
    b.vs_previous = earlier.length ? { tps_per_user: earlier[0].tps_per_user, date: earlier[0].date, pct: pct(b.tps_per_user, earlier[0].tps_per_user) } : null;
  }
  return list;
}

// The current entries for a rendered command, fastest first.
export function benchmarksForFingerprint(resolved, fingerprint) {
  if (!fingerprint) return [];
  // `current_fingerprint` as resolveBenchmarks returns it; `fingerprint` in
  // the page's slimmed copy.
  return resolved.filter((b) => !b.stale && (b.current_fingerprint ?? b.fingerprint) === fingerprint)
    .sort((a, b) => b.tps_per_user - a.tps_per_user);
}

// ── Validation ──────────────────────────────────────────────────────────────

const isAfterOrOn = (a, b) => String(a) >= String(b);

// Cross-field checks (the JSON Schema covers shape). Returns { errors, warnings }.
//   errors   — an unknown protocol, a config the builder can't honor as written
//              (a requested value was adjusted), or one that renders nothing.
//   warnings — stale entries; a recipe changed after the policy cut-over with
//              no current entry (an error when the policy says so).
export function validateBenchmarks(recipe, strategies, taxonomy, resolved = resolveBenchmarks(recipe, strategies, taxonomy)) {
  const errors = [];
  const warnings = [];
  const protocols = benchmarkProtocols(taxonomy);
  for (const b of resolved) {
    const at = `benchmarks[${b.index}]`;
    if (!protocols[b.protocol]) errors.push(`${at}.protocol: unknown protocol "${b.protocol}" (known: ${Object.keys(protocols).join(", ")})`);
    if (b.error) { errors.push(`${at}.config: ${b.error}`); continue; }
    for (const a of b.adjusted) {
      errors.push(`${at}.config.${a.param}: "${a.requested}" can't be selected (${a.reason}); the builder uses "${a.used}"`);
    }
    if (b.stale && !b.error) {
      warnings.push(`${at} (${b.tps_per_user} tok/s/user, ${b.date}) is stale: config renders command ${b.current_fingerprint}, measured on ${b.command_fingerprint}`);
    }
  }
  const policy = taxonomy?.benchmark_policy || {};
  const updated = isoDate(recipe.meta?.date_updated || recipe.meta?.date_added);
  const omni = (recipe.meta?.tasks || []).includes("omni");
  const from = isoDate(policy.required_from);
  if (from && updated && !omni && isAfterOrOn(updated, from)
    && !resolved.some((b) => !b.stale && !b.error)) {
    const msg = `meta.date_updated ${updated} is on or after ${from}: add a current single-user benchmark (benchmarks:) for the configuration this change was tested on`;
    (policy.level === "error" ? errors : warnings).push(msg);
  }
  return { errors, warnings };
}

// ── Authoring stub ──────────────────────────────────────────────────────────

// The YAML entry for the reader's current selection, with every value the
// contributor must not guess (config, fingerprint, protocol) filled in and
// the measured ones left as TODO, plus the bench command as a comment.
export function benchmarkStub({ query, fingerprint, protocolId, protocol, modelId, servedModelName, today }) {
  const config = configFromQuery(query);
  const yamlValue = (v) => (Array.isArray(v) ? `[${v.join(", ")}]` : typeof v === "number" ? String(v) : /^[A-Za-z0-9_.:\-/]+$/.test(v) ? v : JSON.stringify(v));
  const bench = protocolBenchCommand(protocol, { modelId, servedModelName });
  return [
    "benchmarks:",
    `  - config:`,
    ...Object.entries(config).map(([k, v]) => `      ${k}: ${yamlValue(v)}`),
    `    command_fingerprint: "${fingerprint}"`,
    `    protocol: ${protocolId}`,
    `    tps_per_user: 0        # TODO: 1000 / "Mean TPOT (ms)"`,
    `    tpot_ms: 0             # TODO: "Mean TPOT (ms)"`,
    `    ttft_ms: 0             # TODO: "Mean TTFT (ms)"`,
    `    vllm_version: ""       # TODO: \`vllm --version\` or the image tag`,
    `    date: ${today}`,
    `    source: { label: "", href: "" }   # TODO: PR / log / result JSON`,
    ...(bench ? ["    # Measured with:", ...bench.split("\n").map((l) => `    #   ${l}`)] : []),
  ].join("\n");
}
