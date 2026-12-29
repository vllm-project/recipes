// Tuned presets: named, evidence-backed configurations for one hardware
// profile (and optionally one serving strategy and some variants), e.g. the
// InferenceX AgentX lane a vendor team qualified on GB200. A preset is a delta
// on top of the recipe's baseline command, so it never restates shared flags:
//
//   presets:
//     gb200_agentx_pd:
//       label: "AgentX 1P1D"
//       hardware: gb200            # exact profile id (required)
//       strategy: pd_cluster       # optional; absent = every strategy
//       variants: [default]        # optional; absent = every variant
//       workload: "Agentic"        # optional free-text tag
//       default: true              # applied unless the user picks Baseline
//       source: { label, href, key, revision }
//       image: "vllm/vllm-openai:…"  # or { vllm, dynamo, pip: [], model_revision }
//       tp: 4                      # TP width for a native TP strategy
//       pcp: 2                     # split prefill sequences across two ranks
//       select:                    # builder choices the preset implies
//         nodes: 2                 # multi_node_* only: node count
//         pd_router: dynamo
//         pd_connector: moriio     # pd_cluster.yaml `connectors` key
//         frontend: python
//         features: { tool_calling: false, spec_decoding: dspark }
//         dcp: 16
//         kv_offload: simple
//       args: [...]                # every node / both PD roles
//       env: {...}
//       remove_env: [NCCL_DEBUG]   # drop an inherited environment variable
//       remove_args: [--block-size]          # drop inherited flags
//       json_args:                           # edit keys inside JSON-valued flags
//         --speculative-config: { num_speculative_tokens: 4 }   # null deletes a key
//       roles:                     # pd_cluster only; per role: args, env,
//         decode: { nodes: 4, parallelism: tp, args: [...] }   # remove_args, json_args
//       points:                    # named operating points (e.g. per concurrency)
//         c16: { label: "C16", concurrency: 16, default: true, roles: {...} }
//         c32: { label: "C32", concurrency: 32, args: [...], select: {...} }
//       companion_overrides:       # single_node_* only: reconfigure a companion
//         kv_offload:umbp:         # the companion's id (`companions[].feature`)
//           description: "…"       # replaces its description
//           env: { SSD_BYTES: "2000000000000" }   # `export` lines; null drops one
//           command: |             # replaces its command
//       runbook: |                 # prose only: evidence, reproduction, limits
//
// A point has the preset's own delta fields (args, env, remove_env, remove_args,
// json_args, roles, select, image, tp, companion_overrides) and layers on top
// of it, so the preset holds what every point shares. A point can't change the
// hardware, strategy or variants: that is another preset.
//
// The active preset is mounted into the exact-GPU strategy and role layers
// (`strategy_overrides.<s>.hardware_overrides.<hw>` and
// `strategy_overrides.<s>.<role>.hardware_overrides.<hw>`), which synthesis
// already applies last and additively; a role's `nodes` / `parallelism` become
// the `<hw>` entry of that role's hardware-keyed map. `remove_args` and
// `json_args` ride along as `_presetOps`, applied after every arg layer
// (features included). A recipe that moves such blocks into a `default: true`
// preset therefore renders exactly as before, and Baseline drops the lane's
// topology together with its flags.

import { envToExports } from "./env-format.js";
import { validatePdInstanceDelta } from "./pd-instances.js";
import { validateCoordinator } from "./motor-router.js";
import { isAscendPoolOption, validateAscendPoolLaunch, validateSingleEnginePool } from "./ascend-pool-launch.js";
import { applyEnvLayer } from "./recipe-env.js";
export { isAscendPoolOption } from "./ascend-pool-launch.js";

export const BASELINE = "baseline";
const ROLES = ["prefill", "decode"];
const PARALLEL_WIDTHS = ["dp", "tp", "pp", "pcp"];
const STANDALONE_LAYOUT_STRATEGIES = [
  "single_node_tp", "single_node_tep", "single_node_dep",
  "multi_node_tp", "multi_node_tep", "multi_node_dep", "multi_node_tp_dp", "multi_node_tp_pp",
];

export function supportsInstanceTopology(strategyName) {
  return STANDALONE_LAYOUT_STRATEGIES.includes(strategyName);
}

// Pool processes own the physical host and mask. A role-level mask or
// shared_node would introduce a second allocation for the same processes.
export function validatePoolPreset(preset, hardware, architecture) {
  if (preset.shared_node) throw new RangeError("shared_node cannot allocate devices for a pd_launch preset");
  for (const role of ROLES) {
    if (preset.roles?.[role]?.devices !== undefined) {
      throw new RangeError(`roles.${role}.devices conflicts with pd_launch; set devices on its processes`);
    }
  }
  validateAscendPoolLaunch(preset, hardware, architecture);
}

function presetApplies(recipe, p, hwId, strategyName, variantKey) {
  if (p?.hardware !== hwId || (p.strategy && p.strategy !== strategyName)) return false;
  const allowed = recipe.meta?.supported_variants?.[hwId];
  if (variantKey == null) {
    return !allowed || !p.variants?.length || p.variants.some((key) => allowed.includes(key));
  }
  return (!allowed || allowed.includes(variantKey))
    && (!p.variants?.length || p.variants.includes(variantKey));
}

/** Presets that apply to this hardware + strategy (+ variant), strategy-specific first. */
export function matchingPresets(recipe, hwId, strategyName, variantKey) {
  const all = Object.entries(recipe?.presets || {})
    .filter(([, p]) => presetApplies(recipe, p, hwId, strategyName, variantKey));
  return [
    ...all.filter(([, p]) => p.strategy),
    ...all.filter(([, p]) => !p.strategy),
  ].map(([key, p]) => ({ key, ...p }));
}

export function matchingPoolPresets(recipe, hwId, strategyName, variantKey, backend) {
  return matchingPresets(recipe, hwId, strategyName, variantKey)
    .filter((p) => (p.pd_launch || p.single_engine_pool) && isAscendPoolOption(p.select?.kv_offload)
      && recipe.kv_offload_support?.[p.select.kv_offload] !== "unsupported"
      && (!backend || backend === p.select.kv_offload));
}

// The active strategy pill can be clicked again while a pool is selected.
// An explicit preset on the same strategy still changes the deployment.
export function strategySelectionUpdate(recipe, activeStrategy, activePool, strategy, preset) {
  if (activePool && strategy === activeStrategy && !preset) return null;
  const backend = recipe.presets?.[preset]?.select?.kv_offload;
  const update = { strategy, preset, point: "" };
  if (activePool || isAscendPoolOption(backend)) update.kv_offload = backend || "";
  return update;
}

// Preserve an explicitly chosen matching preset. An ambiguous backend on its
// own needs a preset pick; YAML insertion order must not decide the deployment.
export function poolPresetForSelection(recipe, hwId, strategyName, variantKey, backend, presetPick) {
  const options = matchingPoolPresets(recipe, hwId, strategyName, variantKey, backend);
  if (presetPick && options.some((p) => p.key === presetPick)) return presetPick;
  return options.length === 1 ? options[0].key : null;
}

/**
 * The preset key in effect: an explicit matching pick, BASELINE when the user
 * opted out, else the matching default (strategy-specific before
 * hardware-wide), else BASELINE.
 */
export function resolvePresetKey(recipe, hwId, strategyName, pick, variantKey) {
  const options = matchingPresets(recipe, hwId, strategyName, variantKey);
  if (pick === BASELINE) return BASELINE;
  if (pick && options.some((p) => p.key === pick)) return pick;
  return options.find((p) => p.default)?.key ?? BASELINE;
}

/** A preset's points in YAML order, as `{ key, ...point }`. */
export function presetPoints(preset) {
  return Object.entries(preset?.points || {}).map(([key, pt]) => ({ key, ...pt }));
}

/** The point in effect: a valid pick, else the `default: true` point, else the first. */
export function resolvePointKey(preset, pick) {
  const points = presetPoints(preset);
  if (!points.length) return null;
  if (pick && points.some((pt) => pt.key === pick)) return pick;
  return (points.find((pt) => pt.default) || points[0]).key;
}

const concat = (a, b) => (b?.length ? [...(a || []), ...b] : a);
const isObj = (v) => v && typeof v === "object" && !Array.isArray(v);

// Deep merge for JSON edits and `select`: objects merge, anything else
// (including null, which json_args reads as "delete") replaces.
function deepMerge(a, b) {
  if (!isObj(a) || !isObj(b)) return b === undefined ? a : b;
  const out = { ...a };
  for (const [k, v] of Object.entries(b)) out[k] = deepMerge(a[k], v);
  return out;
}

// Compose two layers before synthesis. Keep removals for keys that may come
// from the recipe, unless the later layer explicitly sets them again.
function mergeEnvDelta(out, delta, field = "env") {
  if (delta.env || (out[field] && delta.remove_env?.length)) {
    out[field] = applyEnvLayer({ ...out[field] }, delta);
  }
  if (out.remove_env?.length || delta.remove_env?.length) {
    const removed = new Set(out.remove_env);
    for (const key of Object.keys(delta.env || {})) removed.delete(key);
    for (const key of delta.remove_env || []) removed.add(key);
    if (removed.size) out.remove_env = [...removed];
    else delete out.remove_env;
  }
}

// Delta fields shared by a preset, its roles and its points.
function mergeDelta(a = {}, b = {}) {
  const out = { ...a };
  const args = concat(a.args, b.args);
  const remove = concat(a.remove_args, b.remove_args);
  const json = b.json_args ? deepMerge(a.json_args || {}, b.json_args) : a.json_args;
  mergeEnvDelta(out, b);
  if (args) out.args = args;
  if (remove) out.remove_args = remove;
  if (json) out.json_args = json;
  for (const k of ["nodes", "parallelism", ...PARALLEL_WIDTHS, "dcp", "data_parallel_lb", "devices", "instances"]) if (b[k] !== undefined) out[k] = b[k];
  return out;
}

/** The preset with point `pointKey` (or its default point) layered on. */
export function effectivePreset(preset, pointKey, inheritedRoleMode, hardwareDeviceCount) {
  if (!preset) return null;
  const key = resolvePointKey(preset, pointKey);
  const pt = key ? preset.points[key] : null;
  if (!pt) return preset;
  const out = { ...mergeDelta(preset, pt), point: key };
  if (preset.pd_launch && pt.pd_launch) out.pd_launch = deepMerge(preset.pd_launch, pt.pd_launch);
  if (pt.coordinator) out.coordinator = deepMerge(preset.coordinator || {}, pt.coordinator);
  if (pt.router_port !== undefined) out.router_port = pt.router_port;
  if (pt.shared_node !== undefined) out.shared_node = pt.shared_node;
  const changesSharing = Boolean(out.shared_node) !== Boolean(preset.shared_node);
  out.select = pt.select ? deepMerge(preset.select || {}, pt.select) : preset.select;
  if (pt.companion_overrides) out.companion_overrides = mergeCompanionOverrides(preset.companion_overrides, pt.companion_overrides);
  // A point's image fields layer over the preset's (a point may pin only a
  // different Dynamo commit and keep the preset's vLLM image).
  if (pt.image) out.image = { ...(presetImage(preset.image) || {}), ...presetImage(pt.image) };
  if (preset.roles || pt.roles) {
    out.roles = {};
    for (const role of ROLES) {
      const baseRole = preset.roles?.[role];
      const pointRole = pt.roles?.[role];
      const merged = mergeDelta(baseRole ?? {}, pointRole ?? {});
      // Switching to one shared host discards the dedicated layout. Preserve
      // explicit point fields so validation can report conflicting declarations.
      if (changesSharing && out.shared_node) {
        if (pointRole?.devices === undefined) delete merged.devices;
        if (pointRole?.instances === undefined) delete merged.instances;
      }
      if (baseRole?.tp != null && pointRole?.tp === undefined) {
        // TP/TEP widths qualify a particular pool; DEP widths apply per rank.
        const mode = baseRole.parallelism ?? inheritedRoleMode?.(role);
        const changesMode = mode && pointRole?.parallelism && pointRole.parallelism !== mode;
        const changesNodes = baseRole.nodes != null && pointRole?.nodes != null && pointRole.nodes !== baseRole.nodes;
        const baseDevices = baseRole.devices?.length ?? hardwareDeviceCount;
        const changesDevices = pointRole?.devices != null && pointRole.devices.length !== baseDevices;
        const resizesPool = (mode === "tp" || mode === "tep") && (changesSharing || changesNodes || changesDevices);
        if (changesMode || resizesPool) {
          delete merged.tp;
          merged.parallelism ??= mode;
        }
      }
      if (Object.keys(merged).length) out.roles[role] = merged;
    }
  }
  return out;
}

// A point's entry for a companion layers over the preset's: `command` and
// `description` replace, `env` merges by key (a null drops an inherited key).
function mergeCompanionOverrides(a = {}, b = {}) {
  const out = { ...a };
  for (const [id, o] of Object.entries(b)) {
    const env = o.env ? { ...(a[id]?.env || {}), ...o.env } : a[id]?.env;
    out[id] = { ...(a[id] || {}), ...o, ...(env ? { env } : {}) };
  }
  return out;
}

const leadingComments = (lines) => {
  let i = 0;
  while (i < lines.length && lines[i].trimStart().startsWith("#")) i++;
  return i;
};

// Env exports reach a command only through what it reads from the
// environment: an assignment of its own (`KEY=v cmd`, `export KEY=v`) wins over
// an exported KEY unless its value refers back to $KEY (`${KEY:-default}`,
// `${KEY:+:$KEY}`). Returns the keys such an assignment would shadow.
function shadowedEnvKeys(command, keys) {
  return keys.filter((key) => command.split("\n").some((line) => {
    if (line.trimStart().startsWith("#")) return false;
    const at = line.search(new RegExp(`(^|[\\s;&|(])(export\\s+)?${key}=`));
    if (at < 0) return false;
    return !new RegExp(`\\$\\{?${key}(?![A-Za-z0-9_])`).test(line.slice(at));
  }));
}

/**
 * A companion process (`{ label, description?, command }`, from a feature, a
 * KV Offload option or a strategy) with the active preset's
 * `companion_overrides[id]` applied: `command` and `description` replace the
 * companion's own; `env` becomes `export` lines after the command's leading
 * `#` comments, so the notes still head the tab. Null env values render
 * nothing. Same companion, same tab and gating; only its configuration
 * changes. `shadowed` lists env keys the command assigns itself, which the
 * exports therefore can't change.
 */
export function overrideCompanion(def, override) {
  if (!override) return { description: def.description || "", command: String(def.command).trimEnd() };
  const command = String(override.command ?? def.command).trimEnd();
  const env = Object.fromEntries(Object.entries(override.env || {}).filter(([, v]) => v != null));
  const shadowed = shadowedEnvKeys(command, Object.keys(env));
  const exports = envToExports(env);
  let out = command;
  if (exports) {
    const lines = command.split("\n");
    const at = leadingComments(lines);
    out = [...lines.slice(0, at), exports, ...lines.slice(at)].join("\n");
  }
  return { description: override.description ?? def.description ?? "", command: out, ...(shadowed.length ? { shadowed } : {}) };
}

/** `image` as an object: { vllm?, dynamo?, pip?, model_revision? }. */
export function presetImage(image) {
  if (!image) return null;
  return typeof image === "string" ? { vllm: image } : image;
}

// Add an exact-GPU entry to a value that may be a scalar or a hardware-keyed map.
function mountKeyed(raw, hwId, value) {
  if (value === undefined) return raw;
  const map = raw && typeof raw === "object" ? { ...raw } : raw === undefined ? {} : { default: raw };
  map[hwId] = value;
  return map;
}

function mountLayer(block, delta = {}) {
  delta = delta || {};
  const next = { ...(block || {}) };
  const args = concat(next.extra_args, delta.args);
  mergeEnvDelta(next, delta, "extra_env");
  if (args) next.extra_args = args;
  return next;
}

const argOps = (d) => (d?.remove_args?.length || d?.json_args ? { remove_args: d.remove_args || [], json_args: d.json_args || {} } : null);

/**
 * The recipe with preset `key` (at `opts.point`) mounted for `strategyName`.
 * Returns the recipe unchanged for BASELINE or a preset that doesn't match.
 */
export function withPreset(recipe, key, hwId, strategyName, opts = {}) {
  const raw = key && key !== BASELINE ? recipe?.presets?.[key] : null;
  if (!raw || !presetApplies(recipe, raw, hwId, strategyName, opts.variantKey)) return recipe;
  const p = opts.effectivePreset ?? effectivePreset(raw, opts.point);
  const so = { ...(recipe.strategy_overrides?.[strategyName] || {}) };
  if (p.dp !== undefined) {
    for (const width of PARALLEL_WIDTHS) {
      if (p[width] !== undefined) so[width] = mountKeyed(so[width], hwId, p[width]);
    }
  } else {
    if (p.pcp !== undefined && (strategyName === "single_node_tp" || strategyName === "multi_node_tp")) {
      so.pcp = mountKeyed(so.pcp, hwId, p.pcp);
    }
    if (p.tp !== undefined && strategyName === "multi_node_tp") so.tp = mountKeyed(so.tp, hwId, p.tp);
  }
  so.hardware_overrides = { ...(so.hardware_overrides || {}) };
  so.hardware_overrides[hwId] = mountLayer(so.hardware_overrides[hwId], p);
  const ops = { all: argOps(p), roles: {} };
  for (const [role, delta] of Object.entries(p.roles || {})) {
    const r = { ...(so[role] || {}) };
    r.hardware_overrides = { ...(r.hardware_overrides || {}) };
    r.hardware_overrides[hwId] = mountLayer(r.hardware_overrides[hwId], delta);
    for (const k of ["nodes", "parallelism", ...PARALLEL_WIDTHS, "data_parallel_lb"]) {
      const v = mountKeyed(r[k], hwId, delta?.[k]);
      if (v !== undefined) r[k] = v;
    }
    so[role] = r;
    const roleOps = argOps(delta);
    if (roleOps) ops.roles[role] = roleOps;
  }
  const out = { ...recipe, strategy_overrides: { ...(recipe.strategy_overrides || {}), [strategyName]: so } };
  if (ops.all || Object.keys(ops.roles).length) out._presetOps = ops;
  // The preset's engine image pins the docker command on this GPU, for the
  // variants it covers (exact variant × GPU image, which computeDockerMeta
  // already prefers over model- and brand-wide images).
  // The preset's single-node TP size becomes the exact-GPU entry of the
  // variant `tp` map, which resolveSingleNodeTp already prefers.
  const image = presetImage(p.image)?.vllm;
  const tp = strategyName === "single_node_tp" && Number.isInteger(p.tp) ? p.tp : null;
  if (image || tp) {
    out.variants = { ...(recipe.variants || {}) };
    for (const vk of raw.variants?.length ? raw.variants : Object.keys(out.variants)) {
      if (!presetApplies(recipe, raw, hwId, strategyName, vk)) continue;
      let v = out.variants[vk];
      if (!v) continue;
      if (image) v = { ...v, hardware_overrides: { ...(v.hardware_overrides || {}), [hwId]: { ...(v.hardware_overrides?.[hwId] || {}), docker_image: image } } };
      if (tp) v = { ...v, tp: mountKeyed(v.tp, hwId, tp) };
      out.variants[vk] = v;
    }
  }
  return out;
}

/** The builder choices preset `key` at `point` implies (merged with the point's). */
export function presetSelect(recipe, key, point) {
  const raw = key && key !== BASELINE ? recipe?.presets?.[key] : null;
  return raw ? effectivePreset(raw, point)?.select || null : null;
}

// ── Arg ops (synthesis) ─────────────────────────────────────────────────────

const normFlag = (f) => (typeof f === "string" && f.startsWith("--") ? `--${f.slice(2).replace(/_/g, "-")}` : f);
const takesValue = (next) => next !== undefined && !(typeof next === "string" && next.startsWith("-"));

// A KV connector's name (`MoRIIOConnector`, `SimpleCPUOffloadConnector`) as a
// key of a --kv-transfer-config edit addresses that connector: the value itself
// when it is that connector, else the matching child of a MultiConnector, so a
// lane can tune one connector without restating the composed list.
//
// A connector that isn't in the config is an error, unless the caller passes
// `missing` (a Set): then the edit to that connector is skipped and recorded
// there. The builder needs that — a preset's `select.kv_offload` reaches the
// pills only after the first render with the preset on, and the reader may
// switch the KV Offload option off again — so a connector edit behaves like a
// toggle-owned flag's. Strict renderings turn recorded skips back into errors.
const CONNECTOR_KEY = /^[A-Z][A-Za-z0-9]*Connector[A-Za-z0-9]*$/;
function mergeEdit(base, edit, flag, missing) {
  if (!isObj(edit)) return deepMerge(base, edit);
  let out = base;
  const rest = {};
  for (const [k, v] of Object.entries(edit)) {
    if (!CONNECTOR_KEY.test(k)) { rest[k] = v; continue; }
    if (out?.kv_connector === k) { out = deepMerge(out, v); continue; }
    const children = out?.kv_connector_extra_config?.connectors;
    const i = Array.isArray(children) ? children.findIndex((c) => c?.kv_connector === k) : -1;
    if (i < 0) {
      const message = `json_args: ${flag} has no ${k}`;
      if (!missing) throw new Error(message);
      missing.add(message);
      continue;
    }
    const next = [...children];
    next[i] = deepMerge(children[i], v);
    out = { ...out, kv_connector_extra_config: { ...out.kv_connector_extra_config, connectors: next } };
  }
  return deepMerge(out, rest);
}

function applyJsonEdit(value, edit, flag, missing) {
  let base = {};
  if (value !== undefined) {
    try {
      base = JSON.parse(value);
    } catch {
      base = undefined;
    }
    // Only a JSON object can take key edits (`128` or `"fp8"` parse as JSON too).
    if (!isObj(base)) throw new Error(`json_args: ${flag} value is not a JSON object: ${value}`);
  }
  const prune = (o) => {
    if (Array.isArray(o)) return o.map(prune);
    if (!isObj(o)) return o;
    const out = {};
    for (const [k, v] of Object.entries(o)) if (v !== null) out[k] = prune(v);
    return out;
  };
  return JSON.stringify(prune(mergeEdit(base, edit, flag, missing)));
}

/**
 * Flags a toggle owns: every flag a recipe feature (args, modes, hardware
 * overrides) or a KV Offload option emits. Whether such a flag is on the
 * command is the toggle's call, so a preset only edits it (`select` is how a
 * preset turns the toggle on).
 */
export function toggleOwnedFlags(recipe, taxonomy) {
  const flags = new Set();
  const add = (list) => (list || []).forEach((t) => typeof t === "string" && t.startsWith("--") && flags.add(normFlag(t)));
  const addHo = (ho) => Object.values(ho || {}).forEach((o) => add(o?.args));
  for (const f of Object.values(recipe?.features || {})) {
    add(f?.args);
    addHo(f?.hardware_overrides);
    for (const m of Object.values(f?.modes || {})) { add(m?.args); addHo(m?.hardware_overrides); }
  }
  for (const o of Object.values(taxonomy?.kv_offload || {})) add(o?.args);
  return flags;
}

/**
 * Apply a preset's `remove_args` and `json_args` to a raw arg list. Flags match
 * with `_` and `-` treated alike. `json_args` edits the LAST occurrence of the
 * flag (the one last-wins dedupe keeps); a flag that isn't there yet is added
 * with the edit as its value, unless it is in `editOnly` (toggleOwnedFlags):
 * spec decoding switched off must not leave a `--speculative-config` holding
 * only the preset's tweak. `missing` (optional Set) collects connector edits
 * skipped because that connector isn't in the config (see mergeEdit); without
 * it they throw.
 */
export function applyPresetArgOps(args, ops, editOnly, missing) {
  if (!ops) return args;
  let out = args;
  if (ops.remove_args?.length) {
    const drop = new Set(ops.remove_args.map(normFlag));
    const kept = [];
    for (let i = 0; i < out.length; i++) {
      if (!drop.has(normFlag(out[i]))) { kept.push(out[i]); continue; }
      if (takesValue(out[i + 1])) i++;
    }
    out = kept;
  }
  for (const [flag, edit] of Object.entries(ops.json_args || {})) {
    const want = normFlag(flag);
    let at = -1;
    for (let i = 0; i < out.length; i++) if (normFlag(out[i]) === want && takesValue(out[i + 1])) at = i;
    if (at >= 0) {
      out = [...out];
      out[at + 1] = applyJsonEdit(out[at + 1], edit, flag, missing);
    } else if (!editOnly?.has(want)) {
      // A flag added only to hold skipped connector edits would be `{}`.
      const skipped = missing ? new Set() : undefined;
      const value = applyJsonEdit(undefined, edit, flag, skipped);
      skipped?.forEach((m) => missing.add(m));
      if (skipped?.size && value === "{}") continue;
      out = [...out, flag, value];
    }
  }
  return out;
}

// ── Validation ──────────────────────────────────────────────────────────────

/** Build-time checks the JSON Schema can't express. Returns error strings. */
// `pdConnectors` is pd_cluster.yaml's `connectors` map (select.pd_connector).
export function validatePresets(recipe, taxonomy, strategyIds, kvStoreIds = [], pdConnectors = {}) {
  const errors = [];
  const seenDefault = new Map();
  const frontends = Object.keys(taxonomy?.frontends || {});
  for (const [key, p] of Object.entries(recipe?.presets || {})) {
    const where = `presets.${key}`;
    if (key === BASELINE) errors.push(`${where}: "${BASELINE}" is reserved`);
    if (!taxonomy?.hardware_profiles?.[p.hardware]) errors.push(`${where}.hardware: unknown hardware profile "${p.hardware}"`);
    if (p.strategy && !strategyIds.includes(p.strategy)) {
      errors.push(`${where}.strategy: "${p.strategy}" is not offered by this recipe`);
    }
    const allowed = recipe.meta?.supported_variants?.[p.hardware];
    for (const v of p.variants || []) {
      if (!recipe.variants?.[v]) errors.push(`${where}.variants: no variant "${v}"`);
      if (allowed && !allowed.includes(v)) {
        errors.push(`${where}.variants: "${v}" is excluded by meta.supported_variants.${p.hardware}`);
      }
    }
    const isPd = p.strategy === "pd_cluster";
    const brand = taxonomy?.hardware_profiles?.[p.hardware]?.brand;
    if (p.coordinator && !p.pd_launch) {
      try { validateCoordinator(p, taxonomy?.hardware_profiles?.[p.hardware]); }
      catch (error) { errors.push(`${where}: ${error.message}`); }
    }
    if (p.single_engine_pool) {
      try { validateSingleEnginePool(p, taxonomy?.hardware_profiles?.[p.hardware]); }
      catch (error) { errors.push(`${where}: ${error.message}`); }
    } else if (p.pd_launch || isAscendPoolOption(p.select?.kv_offload)) {
      if (!isPd || brand !== "Huawei"
          || !["ascend", "motor"].includes(p.select?.pd_router) || p.select?.pd_connector !== "mooncake_ascend"
          || !isAscendPoolOption(p.select?.kv_offload) || !p.pd_launch) {
        errors.push(`${where}: pd_launch requires a Huawei pd_cluster preset, Ascend Router or Motor, Mooncake PD connector and an Ascend Store backend`);
      }
      if (p.default || !p.variants?.length) errors.push(`${where}: fixed pool layouts must be opt-in and name the qualified variants`);
      if (p.pd_launch) {
        try { validatePoolPreset(p, taxonomy?.hardware_profiles?.[p.hardware], recipe.model?.architecture); }
        catch (error) { errors.push(`${where}.pd_launch: ${error.message}`); }
      }
    }
    if (p.roles && !isPd) errors.push(`${where}.roles: only a pd_cluster preset has roles`);
    if (p.data_parallel_lb !== undefined && !["multi_node_tp_dp", "multi_node_dep"].includes(p.strategy)) {
      errors.push(`${where}.data_parallel_lb: specify a multi_node_tp_dp or multi_node_dep strategy`);
    }
    if (p.default) {
      const slot = `${p.hardware}|${p.strategy || "*"}|${(p.variants || []).join(",") || "*"}`;
      if (seenDefault.has(slot)) errors.push(`${where}: ${seenDefault.get(slot)} is already the default for this hardware + strategy`);
      else seenDefault.set(slot, key);
    }
    const checkDelta = (d, at) => {
      if ((d?.processes || d?.rank_arg) && !p.pd_launch) errors.push(`${at}: processes and rank_arg require pd_launch`);
      if (recipe.model?.install?.docker === false && presetImage(d?.image)?.vllm) {
        errors.push(`${at}.image: cannot pin a vLLM image when model.install.docker is false`);
      }
      if (Array.isArray(d?.remove_args)) {
        const added = new Set(Array.isArray(d.args) ? d.args.map(normFlag) : []);
        for (const f of d.remove_args) {
          if (!String(f).startsWith("--")) errors.push(`${at}.remove_args: "${f}" is not a --flag`);
          if (added.has(normFlag(f))) errors.push(`${at}: ${f} is both added and removed`);
        }
      }
      for (const [f, edit] of Object.entries(d?.json_args || {})) {
        if (!f.startsWith("--")) errors.push(`${at}.json_args: "${f}" is not a --flag`);
        if (!isObj(edit)) errors.push(`${at}.json_args.${f}: must be an object of keys to set (null deletes)`);
      }
    };
    const checkSelect = (s, at) => {
      if (!s) return;
      if (s.pd_router !== undefined && !isPd) errors.push(`${at}.pd_router: only a pd_cluster preset picks a PD router`);
      // Points may change the default router, but inherit the preset's supported set.
      const router = s.pd_router ?? p.select?.pd_router;
      if (p.supported_pd_routers || router === "motor") {
        if (!isPd || brand !== "Huawei") errors.push(`${at}.pd_router: Motor and supported_pd_routers require a Huawei pd_cluster preset`);
        if (p.supported_pd_routers && (!Array.isArray(p.supported_pd_routers) || !p.supported_pd_routers.includes(router))) {
          errors.push(`${at}.pd_router: select a router listed in ${where}.supported_pd_routers`);
        }
        if ((s.pd_connector ?? p.select?.pd_connector) !== "mooncake_ascend") {
          errors.push(`${at}.pd_connector: Motor and supported_pd_routers require mooncake_ascend`);
        }
      }
      if (s.pd_connector !== undefined) {
        const c = pdConnectors[s.pd_connector];
        if (!isPd) errors.push(`${at}.pd_connector: only a pd_cluster preset picks a KV transfer connector`);
        else if (!c) errors.push(`${at}.pd_connector: unknown connector "${s.pd_connector}"`);
        else if (c.brands?.length && !c.brands.includes(brand)) errors.push(`${at}.pd_connector: ${s.pd_connector} doesn't run on ${p.hardware} (${c.brands.join(" / ")} only)`);
        else if (s.pd_router && !(c.routers || ["vllm"]).includes(s.pd_router)) errors.push(`${at}.pd_connector: ${s.pd_connector} doesn't work behind pd_router ${s.pd_router}`);
      }
      if (s.frontend !== undefined) {
        if (!frontends.includes(s.frontend)) errors.push(`${at}.frontend: unknown frontend "${s.frontend}"`);
        else if (recipe.model?.[`${s.frontend}_frontend`] === "unsupported") errors.push(`${at}.frontend: ${s.frontend} is unsupported by this recipe`);
      }
      for (const [f, v] of Object.entries(s.features || {})) {
        const feat = recipe.features?.[f];
        if (!feat) errors.push(`${at}.features: no feature "${f}"`);
        else if (typeof v === "string" && !feat.modes?.[v]) errors.push(`${at}.features.${f}: no mode "${v}"`);
      }
      if (s.kv_offload !== undefined && s.kv_offload !== false && s.kv_offload !== "off"
          && !taxonomy?.kv_offload?.[s.kv_offload] && !kvStoreIds.includes(s.kv_offload)) {
        errors.push(`${at}.kv_offload: unknown option "${s.kv_offload}"`);
      }
    };
    const gpus = taxonomy?.hardware_profiles?.[p.hardware]?.gpu_count;
    const checkWidths = (d, at) => {
      if (d.dp !== undefined) {
        if (!supportsInstanceTopology(p.strategy)) {
          errors.push(`${at}.dp: select a standalone TP, TEP or DP serving strategy for this topology`);
        }
        return;
      }
      if (d.pp !== undefined) errors.push(`${at}.pp: set dp to declare a standalone parallel layout`);
      for (const field of ["tp", "pcp"]) {
        if (d[field] === undefined) continue;
        if (p.strategy !== "single_node_tp" && p.strategy !== "multi_node_tp") {
          errors.push(`${at}.${field}: only a single_node_tp or multi_node_tp preset sets ${field} without dp`);
        } else if (p.strategy === "single_node_tp" && gpus && d[field] > gpus) {
          errors.push(`${at}.${field}: ${d[field]} exceeds ${p.hardware}'s ${gpus} GPUs`);
        }
      }
    };
    const checkTopology = (d, at) => {
      if (d?.select?.nodes !== undefined && !String(p.strategy || "").startsWith("multi_node_")) {
        errors.push(`${at}.select.nodes: only a multi_node_* preset sets the node count`);
      }
      if (d?.shared_node !== undefined && !isPd) {
        errors.push(`${at}.shared_node: only a pd_cluster preset can declare a shared node`);
      }
      if (isPd && (d.shared_node ?? p.shared_node) === true) {
        if (d.shared_node === true && gpus != null && (!Number.isInteger(gpus) || gpus < 2 || gpus % 2)) {
          errors.push(`${at}.shared_node: ${p.hardware} needs an even number of at least two devices`);
        }
        for (const role of ROLES) {
          const nodes = d.roles?.[role]?.nodes ?? p.roles?.[role]?.nodes;
          if (nodes != null && nodes !== 1) {
            errors.push(`${at}.roles.${role}.nodes: shared_node requires one node per role (got ${nodes})`);
          }
        }
      }
      if (d?.router_port !== undefined && !isPd) errors.push(`${at}.router_port: only a pd_cluster preset sets the router port`);
    };
    const checkRoles = (delta, at) => {
      for (const [role, d] of Object.entries(delta.roles || {})) {
        const rolePath = `${at}.roles.${role}`;
        if (!isObj(d)) {
          errors.push(`${rolePath}: expected a role object`);
          continue;
        }
        checkDelta(d, rolePath);
        const dp = d?.dp ?? p.roles?.[role]?.dp;
        const mode = d?.parallelism ?? p.roles?.[role]?.parallelism;
        if (dp > 1 && mode && mode !== "dep") errors.push(`${rolePath}.dp: DP > 1 requires parallelism: dep`);
        if (delta !== p && (d.processes || d.rank_arg)) errors.push(`${rolePath}: define the launch processes and rank mode on the preset`);
        if (d?.pcp > 1 && role !== "prefill") errors.push(`${rolePath}.pcp: only the prefill pool sets pcp`);
        if (Array.isArray(d?.instances)) {
          if (delta.shared_node ?? p.shared_node) {
            errors.push(`${rolePath}.instances: independent instances require dedicated nodes`);
          }
          d.instances.forEach((instance, index) => {
            const instancePath = `${rolePath}.instances[${index}]`;
            checkDelta(instance, instancePath);
            for (const error of validatePdInstanceDelta(instance)) errors.push(`${instancePath}: ${error}`);
          });
        }
        if (d?.dcp !== undefined && !p.pd_launch) errors.push(`${rolePath}.dcp: requires a pd_launch preset`);
        if (d?.devices === undefined) continue;
        if (delta.shared_node ?? p.shared_node) {
          errors.push(`${rolePath}.devices: shared_node assigns this role's devices automatically`);
        }
        if (Array.isArray(d.devices) && gpus != null && d.devices.some((id) => id >= gpus)) {
          errors.push(`${rolePath}.devices: device IDs on ${p.hardware} must be below ${gpus}`);
        }
      }
    };
    // Companions render only on single-node commands, so an override anywhere
    // else would be silently ignored. The id must name a companion source;
    // whether the configuration actually runs it is checked by the strict
    // preset renderings (synthesis reports an override it couldn't apply).
    const checkCompanions = (d, at) => {
      if (!d?.companion_overrides) return;
      if (!String(p.strategy || "").startsWith("single_node_")) {
        errors.push(`${at}.companion_overrides: only a single_node_* preset has companion processes`);
      }
      for (const id of Object.keys(d.companion_overrides)) {
        const colon = id.indexOf(":");
        const [kind, name] = colon < 0 ? ["feature", id] : [id.slice(0, colon), id.slice(colon + 1)];
        const opt = kind === "kv_offload" ? taxonomy?.kv_offload?.[name] : null;
        const known = opt ? opt.companion || Object.values(opt.hardware_overrides || {}).some((o) => o?.companion)
          : kind === "strategy" ? name === p.strategy
            : kind === "feature" ? recipe.features?.[name]?.companion : false;
        if (!known) {
          errors.push(`${at}.companion_overrides.${id}: no such companion (use a feature key, kv_offload:<option> or strategy:${p.strategy || "<strategy>"})`);
        }
      }
    };
    checkDelta(p, where);
    checkCompanions(p, where);
    checkTopology(p, where);
    checkSelect(p.select || {}, `${where}.select`);
    checkRoles(p, where);
    const points = presetPoints(p);
    if (!points.length) checkWidths(p, where);
    if (points.filter((pt) => pt.default).length > 1) errors.push(`${where}.points: more than one default point`);
    for (const pt of points) {
      const at = `${where}.points.${pt.key}`;
      if (isAscendPoolOption(pt.select?.kv_offload) && !p.pd_launch && !p.single_engine_pool) errors.push(`${at}: select the Ascend pool on the preset`);
      if (pt.pd_launch && !p.pd_launch) errors.push(`${at}.pd_launch requires a pd_launch preset`);
      if (p.pd_launch || p.single_engine_pool || p.coordinator || pt.coordinator) {
        const active = effectivePreset(p, pt.key, undefined, gpus);
        if ((p.pd_launch || p.single_engine_pool) && active.select?.kv_offload !== p.select?.kv_offload)
          errors.push(`${at}: a pool point must keep its preset backend`);
        try {
          if (!p.pd_launch) validateCoordinator(active, taxonomy?.hardware_profiles?.[p.hardware]);
          if (p.single_engine_pool) validateSingleEnginePool(active, taxonomy?.hardware_profiles?.[p.hardware]);
          else if (p.pd_launch) validatePoolPreset(active, taxonomy?.hardware_profiles?.[p.hardware], recipe.model?.architecture);
        } catch (error) { errors.push(`${at}: ${error.message}`); }
      }
      if (pt.roles && !isPd) errors.push(`${at}.roles: only a pd_cluster preset has roles`);
      checkDelta(pt, at);
      checkCompanions(pt, at);
      checkWidths({ ...p, ...pt }, at);
      checkTopology(pt, at);
      checkSelect(pt.select, `${at}.select`);
      checkRoles(pt, at);
    }
  }
  return errors;
}
