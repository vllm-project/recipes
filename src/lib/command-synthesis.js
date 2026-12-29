import { ascendDockerArgv, ascendDockerFlags, ascendDockerOptions, ascendWorkerMounts } from "./ascend-docker.js";
import { ascendPdRouters, buildMotorRouter, coordinatorPorts, directCoordinatorBind, fixedAscendTransfer, motorLayerwise } from "./motor-router.js";
import { reserveTransferPorts } from "./transfer-ports.js";
import { resolveInstanceTopology, supportsDcpSize, validateInstanceDeviceIds, validateInstanceDeviceMask } from "./instance-topology.js";
import { poolProcessFlags, poolRoleMeta, renderAscendPoolLaunch, renderSingleEnginePool, singleEnginePoolConnector, validateSingleEnginePool, verifyPoolProcessFlags } from "./ascend-pool-launch.js";
import { BASELINE, applyPresetArgOps, effectivePreset, overrideCompanion, toggleOwnedFlags, matchingPresets, presetImage, presetPoints, resolvePresetKey, supportsInstanceTopology, validatePoolPreset, withPreset } from "./recipe-presets.js";
import { isEnvPassthrough, shellEnvAssignment, shellEnvValue, shellQuote } from "./env-format.js";
import { pdInstanceHostValue, pdInstanceTransfer, pdNodeHost, recordPdInstanceTransfer, setPdInstanceEngineId, validatePdInstanceDelta } from "./pd-instances.js";
import { applyEnvLayer, removeEnvKeys } from "./recipe-env.js";
export { supportsAscendUb } from "./ascend-docker.js";

/**
 * Core command synthesis: Recipe + Variant + Strategy + Hardware + Features → vllm serve command.
 * Pure functions, no I/O.
 */

// NVL4-only env vars: NCCL symmetric memory + cross-node NVLink kernels +
// UCX device selection. Tuned for GB200/GB300 NVL4 trays (NVL72 rack with
// NVLink between nodes); on plain HGX nodes they're either inert or harmful,
// so they're filtered out unless the user picks an NVL4 tray profile.
const NVL4_ONLY_ENV_KEYS = new Set([
  "VLLM_USE_NCCL_SYMM_MEM",
  "NCCL_CUMEM_ENABLE",
  "NCCL_MNNVL_ENABLE",
  "NCCL_NVLS_ENABLE",
  "UCX_NET_DEVICES",
]);
const NVL4_HW_IDS = new Set(["gb200", "gb300", "vr200"]);

// Serving frontends are defined once in `taxonomy.frontends` (label + the env
// each one sets). Python is the baseline every recipe can fall back to; any
// other frontend can be opted out per recipe with
// `model.<frontend>_frontend: unsupported` (e.g. `rust_frontend`).
export const FALLBACK_FRONTEND = "python";

export function isFrontendSupported(recipe, frontend, variant = {}) {
  return frontend === FALLBACK_FRONTEND || (
    recipe.model?.[`${frontend}_frontend`] !== "unsupported"
    && (!variant.supported_frontends || variant.supported_frontends.includes(frontend))
  );
}

// Resolve the frontend a command is rendered for: the requested one (URL,
// saved state, pill click), else the recipe's `default_frontend`, falling back
// to Python when that frontend is unknown to the taxonomy or unsupported by the
// recipe — so a stale `?frontend=rust` link can never emit a broken command.
export function resolveFrontend(recipe, frontend, taxonomy, variant = {}) {
  const wanted = frontend || recipe.model?.default_frontend;
  if (!wanted || !taxonomy?.frontends?.[wanted]) return FALLBACK_FRONTEND;
  return isFrontendSupported(recipe, wanted, variant) ? wanted : FALLBACK_FRONTEND;
}

export function resolveInstall(recipe, variant = {}) {
  return { ...recipe.model?.install, ...variant.install };
}

// The command vLLM's install guide gives for nightly wheels. No `--pre`: uv
// reads the nightly index first, where every vllm build is a pre-release, so it
// is selected anyway, and `--pre` would also pull pre-release dependencies.
//
// Never point at a CUDA-tagged nightly subdirectory. vLLM moved its default
// CUDA build from 13.0 to 13.2 on 2026-11-10 (vllm-project/vllm#55387), and
// `/nightly/cu130` has been frozen since (last build 0.34.0rc1.dev156), like
// `/nightly/cu129` before it. A frozen index resolves to the PyPI release
// instead of a nightly (#1290). When the default CUDA version moves again,
// update the version named in the note below.
export function nvidiaNightlyPipInstall(minVersion) {
  return {
    command: `uv venv
source .venv/bin/activate
uv pip install -U vllm --torch-backend=auto \\
  --extra-index-url https://wheels.vllm.ai/nightly`,
    note: `${minVersion ? `vLLM ${minVersion} isn't released yet — nightly required` : "Nightly required"}. Nightly wheels are built for CUDA 13.2 (cu132) and need an NVIDIA driver that supports it.`,
  };
}

export function isFeatureAllowedForVariant(variant, featureKey) {
  return !variant?.supported_features || variant.supported_features.includes(featureKey);
}

// Enabling one of these features disables the other.
export const FEATURE_MUTEX = { text_only: "encoder_parallel", encoder_parallel: "text_only" };

// Restore defaults the previous variant could not offer, preserving explicit choices.
export function restoreVariantDefaults(features, previousVariant, defaults, presetFeatures = {}) {
  const next = [...features];
  for (const key of defaults) {
    if (!isFeatureAllowedForVariant(previousVariant, key) && presetFeatures[key] !== false
        && !next.includes(key) && !next.includes(FEATURE_MUTEX[key])) next.push(key);
  }
  return next;
}

/**
 * Normalize gpu_generation to a single string for hardware_overrides lookup.
 */
function normalizeGeneration(gen) {
  if (Array.isArray(gen)) {
    // ada/blackwell consumer cards → use first
    return gen[0];
  }
  return gen;
}

/**
 * Auto-fit TP for single_node_tp: binary — TP=1 when the weights fit on a
 * single GPU, otherwise fan out to the full node (TP=gpu_count). Skips
 * intermediate sizes (TP=2/4) intentionally: on a multi-GPU node users
 * generally want either single-GPU serving (lowest overhead) or full-node
 * sharding (max throughput); half-node TP leaves GPUs idle without the
 * latency wins that would justify it.
 */
function autoFitTp(vramMinGb, perGpuVram, gpuCount) {
  if (!vramMinGb || !perGpuVram || perGpuVram <= 0) return gpuCount;
  return vramMinGb <= perGpuVram ? 1 : gpuCount;
}

/**
 * Resolve a hardware-keyed map: exact GPU id > generation > brand (lowercase)
 * > `default`. The first key present wins; undefined when none match. Shared
 * by variant `tp` maps and `strategy_hardware` gates.
 */
export function hardwareKeyedValue(map, hwProfile, hwProfileId) {
  if (!map || typeof map !== "object") return undefined;
  const gen = normalizeGeneration(hwProfile?.generation || hwProfile?.gpu_generation);
  const brand = typeof hwProfile?.brand === "string" ? hwProfile.brand.toLowerCase() : null;
  return (hwProfileId != null ? map[hwProfileId] : undefined)
    ?? (gen ? map[gen] : undefined)
    ?? (brand ? map[brand] : undefined)
    ?? map.default;
}

/**
 * The entries of a `hardware_overrides` map (recipe, variant or strategy level)
 * that apply to one GPU:
 *   - `general`: the most specific family key present, `arch:<compute_arch>` >
 *     generation > lowercase brand > `default` (one wins, so a `hopper` block
 *     takes precedence over an `nvidia` fallback);
 *   - `exact`: the GPU's own profile id.
 * Callers apply `general` and then `exact`, so an exact-GPU entry adds to the
 * family entry instead of replacing it. Every level shares this keyspace.
 */
export function hardwareOverrideEntries(map, hwProfile, hwProfileId) {
  if (!map || typeof map !== "object" || Array.isArray(map)) return { general: undefined, exact: undefined };
  const gen = normalizeGeneration(hwProfile?.generation || hwProfile?.gpu_generation);
  const brand = typeof hwProfile?.brand === "string" ? hwProfile.brand.toLowerCase() : null;
  const arch = hwProfile?.compute_arch;
  const general = (arch ? map[`arch:${arch}`] : undefined)
    ?? (gen ? map[gen] : undefined)
    ?? (brand ? map[brand] : undefined)
    ?? map.default;
  return { general, exact: hwProfileId != null ? map[hwProfileId] : undefined };
}

/** Split an argv fragment into `{ flag, value? }` units (positional tokens dropped). */
function argUnits(args) {
  const units = [];
  for (let i = 0; i < (args || []).length; i++) {
    const cur = args[i];
    if (typeof cur !== "string" || !cur.startsWith("-")) continue;
    const next = args[i + 1];
    if (next !== undefined && !(typeof next === "string" && next.startsWith("-"))) {
      units.push({ flag: cur, value: next });
      i++;
    } else {
      units.push({ flag: cur });
    }
  }
  return units;
}

/**
 * A variant's exact-GPU args are emitted early, with the variant's own args,
 * so a family entry emitted later could override them under last-wins dedupe.
 * Returns the exact-GPU units to emit again after the family entries: only
 * those whose flag a family entry set to a different value, so flags with no
 * conflict keep their position in the command.
 */
function exactArgsOverFamily(exactArgs, familyArgs) {
  const family = new Map(argUnits(familyArgs).map((u) => [u.flag, u.value]));
  return argUnits(exactArgs)
    .filter((u) => family.has(u.flag) && family.get(u.flag) !== u.value)
    .flatMap((u) => (u.value === undefined ? [u.flag] : [u.flag, u.value]));
}

/**
 * Resolve a numeric parallel size. A recipe may use a bare number or a
 * hardware-aware map keyed by exact GPU id, compute architecture, generation,
 * brand, or `default`.
 */
function parallelSizeForHardware(raw, hwProfile, hwProfileId) {
  if (typeof raw === "number") return raw;
  return raw?.[hwProfileId] ?? raw?.[`arch:${hwProfile?.compute_arch}`]
    ?? hardwareKeyedValue(raw, hwProfile, hwProfileId);
}

function nativeParallelSize(recipe, strategyName, key, hwProfile, hwProfileId) {
  if (strategyName !== "single_node_tp" && strategyName !== "multi_node_tp") return undefined;
  return parallelSizeForHardware(recipe?.strategy_overrides?.[strategyName]?.[key], hwProfile, hwProfileId);
}

export function resolveNativePcp(recipe, strategyName, hwProfile, hwProfileId) {
  return nativeParallelSize(recipe, strategyName, "pcp", hwProfile, hwProfileId) ?? 1;
}

// vLLM's short, underscored and --flag=value spellings refer to the same axis.
// Normalize the final layers of an explicitly declared native PCP launch so
// capacity checks, the exposed sizes, and CLI last-wins ordering all agree.
const nativeParallelFlags = {
  "-tp": "--tensor-parallel-size", "-pcp": "--prefill-context-parallel-size",
  "-pp": "--pipeline-parallel-size", "-dp": "--data-parallel-size", "-dcp": "--decode-context-parallel-size",
  "-n": "--nnodes", "-r": "--node-rank",
};
const nativeLongFlags = new Set([...Object.values(nativeParallelFlags), "--dcp-comm-backend"]);
const pcpRoleFlags = new Set(["--port", "--kv-transfer-config", "--decode-context-parallel-size", "--dcp-comm-backend"]);
const ascendPcpRoleFlags = new Set([...pcpRoleFlags, "--data-parallel-rpc-port"]);
const dpLaunchAliases = {
  "-dpl": "--data-parallel-size-local", "-dpn": "--data-parallel-rank", "-dpr": "--data-parallel-start-rank",
  "-dpa": "--data-parallel-address", "-dpb": "--data-parallel-backend",
  "-dph": "--data-parallel-hybrid-lb", "-dpe": "--data-parallel-external-lb", "-dpm": "--data-parallel-multi-port-external-lb",
};
const dpRankFlags = ["--data-parallel-rank", "--data-parallel-start-rank"];
const dpLbFlags = ["--data-parallel-hybrid-lb", "--data-parallel-external-lb", "--data-parallel-multi-port-external-lb"];
const structuredPdFlags = new Set([...ascendPcpRoleFlags, ...nativeLongFlags, ...Object.values(dpLaunchAliases),
  "--distributed-executor-backend", "--master-addr", "--headless", "--device-ids"]);

function parallelArgValues(args) {
  const aliases = {
    ...nativeParallelFlags,
    ...dpLaunchAliases,
  };
  return new Map(args.flatMap((token, i) => {
    if (typeof token !== "string" || !/^--?\w/.test(token)) return [];
    const [flag, ...value] = token.split("=");
    return [[aliases[flag] || flag.replaceAll("_", "-"), value.length ? value.join("=") : args[i + 1]]];
  }));
}

function normalizePcpArgs(args, flags) {
  return args.flatMap((arg) => {
    if (typeof arg !== "string" || !arg.startsWith("-")) return [arg];
    const eq = arg.indexOf("=");
    const key = (eq < 0 ? arg : arg.slice(0, eq)).replaceAll("_", "-");
    const flag = key === "-dpp" ? "--data-parallel-rpc-port" : nativeParallelFlags[key] || dpLaunchAliases[key] || key;
    if (!flags.has(flag)) return [arg];
    return eq < 0 ? [flag] : [flag, arg.slice(eq + 1)];
  });
}

function nativePcpArgs(args, declaredPcp, declaredTp, nodes, rank, devicesPerNode) {
  const out = normalizePcpArgs(args, nativeLongFlags);
  const value = (flag, fallback = 1) => Number(lastFlagValue(out, flag) ?? fallback);
  const pcp = value("--prefill-context-parallel-size");
  if (!Number.isInteger(pcp) || pcp < 1 || (declaredPcp !== undefined && pcp !== declaredPcp)) {
    throw new RangeError("PCP size must be a positive integer matching the declared pcp.");
  }
  if (pcp === 1 && declaredTp === undefined) return out;
  const tp = value("--tensor-parallel-size");
  const pp = value("--pipeline-parallel-size");
  const dp = value("--data-parallel-size");
  if (declaredTp !== undefined && tp !== declaredTp) {
    throw new RangeError("PCP launch --tensor-parallel-size conflicts with the declared tp.");
  }
  const world = tp * pcp * pp * dp;
  if (![tp, pp, dp].every((size) => Number.isInteger(size) && size >= 1) ||
      value("--nnodes") !== nodes || value("--node-rank", 0) !== rank ||
      world % nodes || world > nodes * devicesPerNode) {
    throw new RangeError(`PCP layout (TP ${tp}, PCP ${pcp}, PP ${pp}, DP ${dp}) must fit evenly across ${nodes} node(s) of ${devicesPerNode} devices.`);
  }
  if (pcp === 1) return out;
  const dcp = value("--decode-context-parallel-size");
  if (!supportsDcpSize({ tp, pcp }, dcp)) {
    throw new RangeError(`PCP launch requires DCP 1, PCP (${pcp}) or TP × PCP (${tp * pcp}); got ${dcp}.`);
  }
  const dcpBackend = lastFlagValue(out, "--dcp-comm-backend");
  if (dcp > 1 && dcpBackend && dcpBackend !== "ag_rs") {
    throw new RangeError("PCP with upstream DCP requires the ag_rs communication backend.");
  }
  return out;
}

// An internal-LB service has one HTTP head. An MP follower joins the world
// process group; a host containing complete DP replicas starts EngineCores
// at its DP offset. vLLM distinguishes these two uses of --headless.
function standaloneNodeArgs(layout, nodes, rank, masterAddr) {
  const args = ["--tensor-parallel-size", String(layout.tp)];
  if (layout.pp > 1) args.push("--pipeline-parallel-size", String(layout.pp));
  if (layout.pcp > 1) args.push("--prefill-context-parallel-size", String(layout.pcp));
  args.push("--data-parallel-size", String(layout.dp), "--data-parallel-size-local", String(layout.dpLocal));
  if (nodes > 1 && layout.dp > 1) args.push("--data-parallel-address", masterAddr);
  if (layout.nodesPerReplica > 1) {
    args.push("--nnodes", String(nodes), "--node-rank", String(rank), "--master-addr", masterAddr);
  } else if (rank > 0) {
    args.push("--data-parallel-start-rank", String(rank * layout.dpLocal));
  }
  if (rank > 0) args.push("--headless");
  return args;
}

function checkStandaloneNodeArgs(args, nodeArgs, layout, nodes) {
  const out = normalizePcpArgs(args, structuredPdFlags);
  // Compare the effective widths even when the generated command omits vLLM's defaults.
  const defaults = [["--pipeline-parallel-size", "1"], ["--prefill-context-parallel-size", "1"]];
  const flags = new Map([...defaults, ...parallelArgValues(out)]);
  const expected = new Map([...defaults, ...parallelArgValues(nodeArgs)]);
  for (const flag of [...expected.keys(), "--headless", "--nnodes", "--node-rank",
    ...dpRankFlags, ...dpLbFlags]) {
    if (flags.has(flag) !== expected.has(flag) || (flag !== "--headless" && flags.get(flag) !== expected.get(flag))) {
      throw new RangeError(`Instance topology: ${flag} conflicts with the selected layout or load balancing mode.`);
    }
  }
  const executor = flags.get("--distributed-executor-backend");
  if ((executor !== undefined && executor !== "mp" && !(nodes === 1 && layout.devicesPerReplica === 1 && executor === "uni"))
    || (flags.has("--data-parallel-backend") && flags.get("--data-parallel-backend") !== "mp")) {
    throw new RangeError("Instance topology: this layout requires multiprocessing; use the mp executor and data-parallel backend.");
  }
  return out;
}

function checkStandaloneDcp(args, layout) {
  const flags = parallelArgValues(args);
  const dcp = Number(flags.get("--decode-context-parallel-size") ?? 1);
  if (!supportsDcpSize(layout, dcp)) {
    throw new RangeError(`Instance topology: DCP ${dcp} is incompatible with TP ${layout.tp} and PCP ${layout.pcp}.`);
  }
  if (layout.pcp > 1 && dcp > 1 && flags.has("--dcp-comm-backend") && flags.get("--dcp-comm-backend") !== "ag_rs") {
    throw new RangeError("Instance topology: PCP with upstream DCP requires the ag_rs communication backend.");
  }
}

/**
 * Serving-strategy per-GPU gate (`strategy_hardware`), layered on the
 * membership default: a strategy listed in `compatible_strategies` is
 * supported everywhere, one left out is supported nowhere. `strategy_hardware`
 * overrides that default per hardware in either direction — `unsupported`
 * opts a listed strategy out of a GPU; `supported` opts an unlisted one in
 * (which also adds it to the offered set, see effectiveCompatibleStrategies).
 * Maps take the variant-`tp` keyspace — exact GPU id > generation > brand >
 * `default` — where an explicit `default:` beats the membership baseline.
 */
export function isStrategySupportedOnHardware(recipe, strategyName, hwProfile, hwProfileId) {
  const gate = hardwareKeyedValue(
    recipe?.strategy_hardware?.[strategyName], hwProfile, hwProfileId
  );
  if (gate != null) return gate !== "unsupported";
  return (recipe?.compatible_strategies || []).includes(strategyName);
}

/**
 * Strategies a recipe offers anywhere: `compatible_strategies` plus opt-ins —
 * a strategy absent from the list but granted `supported` somewhere in
 * `strategy_hardware` is appended, so a layout validated on a few GPUs is
 * declared once (the grants) instead of listed globally and opted out
 * everywhere else. Grant-less strategy_hardware entries (pure opt-outs for
 * unlisted strategies) add nothing.
 */
export function effectiveCompatibleStrategies(recipe) {
  const listed = recipe?.compatible_strategies || [];
  const optIns = Object.entries(recipe?.strategy_hardware || {})
    .filter(([s, map]) => !listed.includes(s)
      && map && typeof map === "object"
      && Object.values(map).includes("supported"))
    .map(([s]) => s);
  const all = optIns.length ? [...listed, ...optIns] : listed;
  // pd_cluster always renders last in the Strategy row, after any opt-ins.
  return all.includes("pd_cluster") && all[all.length - 1] !== "pd_cluster"
    ? [...all.filter((s) => s !== "pd_cluster"), "pd_cluster"]
    : all;
}

/**
 * Single-node TP size for a recipe/variant/hardware triple. Exported so
 * the UI ("using N of M GPUs" hint) uses the same rule as the generated
 * command. See the precedence note in resolveCommand.
 */
export function resolveSingleNodeTp(
  recipe,
  variant,
  hwProfile,
  strategyName = "single_node_tp",
  hwProfileId = null,
) {
  const gpuCount = typeof hwProfile?.gpu_count === "number" ? hwProfile.gpu_count : 1;
  const isCpu = hwProfile?.generation === "cpu";
  if (strategyName !== "single_node_tp") return gpuCount;
  // Variant-level override beats recipe-level. Used when a non-default variant
  // (typically an FP8-block-quantized sibling) needs a smaller TP than the
  // bf16 default — e.g. moe_intermediate_size=1536 demands TP ≤ 4 under FP8
  // block_n=128, while bf16 happily runs at TP=8. A map supports variants
  // whose documented deployment differs by GPU (e.g. TP1 B300 / TP2 H200).
  const pcp = resolveNativePcp(recipe, strategyName, hwProfile, hwProfileId);
  const tp = parallelSizeForHardware(variant?.tp, hwProfile, hwProfileId)
    ?? nativeParallelSize(recipe, strategyName, "tp", hwProfile, hwProfileId);
  if (typeof tp === "number" && tp > 0) {
    // CPU profiles retain gpu_count only for compatibility with the generic
    // hardware schema. It is not a physical CPU or NUMA-node limit.
    // A declared PCP layout is checked against the final launch below.
    return isCpu || pcp > 1 ? tp : Math.min(tp, gpuCount);
  }
  const perGpuVram = hwProfile?.vram_gb && gpuCount ? hwProfile.vram_gb / gpuCount : 0;
  const vramMinGb = variantVramMinimumGb(variant, hwProfileId);
  return autoFitTp(vramMinGb, perGpuVram, Math.max(1, Math.floor(gpuCount / pcp)));
}

/**
 * Given a recipe and hardware profile, recommend the default strategy.
 *
 * Tensor Parallel is the default for every model — it's the most widely
 * tested, works for both dense and MoE. TEP / DEP / PD-cluster are
 * advanced strategies that users can opt into explicitly.
 */
export function recommendStrategy(recipe, _hwProfile, nodeCount = 1) {
  const compatible = effectiveCompatibleStrategies(recipe);
  // Recipe-level override — useful when the global TP-first preference is wrong
  // for a model (e.g. MoE recipes where TEP/DEP is the intended default and TP
  // is offered only as a latency-oriented alternative).
  const explicit = recipe.default_strategy;
  if (explicit && compatible.includes(explicit)) {
    if (nodeCount > 1 && explicit.startsWith("single_node_")) {
      // Single-node default at >1 node: prefer the multi-node sibling so a
      // recipe whose single-node default is single_node_tep doesn't fall back
      // to the global multi-node preference order (which puts dep before tep).
      const sibling = explicit.replace(/^single_node_/, "multi_node_");
      if (compatible.includes(sibling)) return sibling;
    } else {
      return explicit;
    }
  }
  if (nodeCount > 1) {
    if (compatible.includes("multi_node_tp")) return "multi_node_tp";
    if (compatible.includes("multi_node_dep")) return "multi_node_dep";
    if (compatible.includes("multi_node_tep")) return "multi_node_tep";
  }
  if (compatible.includes("single_node_tp")) return "single_node_tp";
  return compatible[0] || "single_node_tp";
}

/** Most nodes the builder offers for one deployment, and per PD pool. */
export const MAX_NODES = 16;

/**
 * Follower node ranks of an `nodes`-node deployment: [1, 2, … nodes-1].
 * Rank 0 is the head, so an n-node cluster renders n-1 worker commands — each
 * with its own --node-rank / --data-parallel-start-rank.
 */
export function followerRanks(nodes) {
  return Array.from({ length: Math.max(0, (nodes || 1) - 1) }, (_, i) => i + 1);
}

/** One `strategy_min_gpus` block → the floor it declares for `key`. */
function minGpusFromBlock(block, key) {
  if (block == null) return 0;
  if (typeof block === "number") return block;
  return block[key] ?? block[`multi_node_${key}`] ?? block[`single_node_${key}`] ?? 0;
}

/**
 * Recipe GPU floor (`strategy_min_gpus`) for a strategy id or a PD pool mode
 * ("tp"/"tep"/"dep"). Scalar = one bar for every strategy, map = per-strategy
 * bars. Absent = 0, so recipes that don't declare it are never gated.
 *
 * The map also accepts exact-GPU-id keys (`h100: 32`, or a nested per-strategy
 * map) — a hardware-conditional floor layered on top of the strategy bars,
 * highest wins. Use it when one GPU needs a bigger cluster than the recipe
 * baseline (K3's 1.68 TB of weights fits 2 H200 nodes but needs 4 on H100).
 * Only exact GPU ids are read here, not generations — GPUs of one generation
 * differ in VRAM, which is exactly what moves the floor.
 */
export function minGpusForStrategy(recipe, key, gpuId) {
  const cfg = recipe?.strategy_min_gpus;
  if (cfg == null) return 0;
  if (typeof cfg === "number") return cfg;
  return Math.max(
    minGpusFromBlock(cfg, key),
    gpuId ? minGpusFromBlock(cfg[gpuId], key) : 0,
  );
}

/** Nodes needed to clear that floor at `gpusPerNode` GPUs per node. */
export function nodesForStrategy(recipe, key, gpusPerNode, gpuId) {
  return Math.ceil(minGpusForStrategy(recipe, key, gpuId) / (gpusPerNode || 8)) || 1;
}

/**
 * The node count a Strategy pick moves to. The builder offers single_node_*
 * only at 1 node and multi_node_* only above it, so a pick from elsewhere (a
 * preset of another strategy) must move the count, or the pick is dropped and
 * the page silently stays put. Multi-node grows to its GPU floor (at least
 * 2); other strategies only grow to theirs.
 */
export function nodeCountForStrategyPick(recipe, strategies, strategy, nodeCount, gpusPerNode, gpuId) {
  const deploy = strategies?.[strategy]?.deploy_type;
  if (deploy === "single_node") return 1;
  const needed = nodesForStrategy(recipe, strategy, gpusPerNode, gpuId);
  return Math.max(nodeCount, deploy === "multi_node" ? Math.max(2, needed) : needed);
}

/**
 * Reconcile the builder's node count when switching hardware or variant.
 * Bumps 1 -> multiNodeFloor when the new (hardware, variant) pair cannot run
 * single-node; unbumps >1 -> 1 when the target hardware cannot scale, is XPU,
 * offers no multi-node strategy, or fits single-node on a recipe whose default
 * is single-node. Returns `null` when the current `nodeCount` can stand.
 */
export function nodeCountForSelectionChange(
  recipe,
  strategies,
  hwProfile,
  variant,
  hwId,
  nodeCount,
  { supportsMultiNode = true, strategyOverride = "" } = {},
) {
  const scalable = isHardwareScalable(hwProfile);
  const fitsSingle = !needsMultiNode(recipe, strategies, hwProfile, variant, hwId);
  const recipeDefaultsSingleNode =
    typeof recipe.default_strategy === "string" && recipe.default_strategy.startsWith("single_node_");
  if (nodeCount === 1 && supportsMultiNode && scalable && !fitsSingle && hwProfile?.generation !== "xpu") {
    return multiNodeFloor(recipe, strategies, hwProfile, hwId, strategyOverride);
  }
  if (nodeCount > 1 && (!scalable || hwProfile?.generation === "xpu"
    || (fitsSingle && recipeDefaultsSingleNode)
    || multiNodeUnavailable(recipe, strategies, hwProfile, variant, hwId))) {
    return 1;
  }
  return null;
}

/**
 * The node count a multi-node selection opens on: the `strategy_min_gpus` floor
 * of the strategy it will actually run — `requested` (from the URL, saved state
 * or the Strategy row) when it can run multi-node here, else the recommendation
 * — and at least 2. PD pools size themselves, so they don't move this count.
 */
export function multiNodeFloor(recipe, strategies, hwProfile, hwId, requested = null) {
  const deploy = (s) => strategies[s]?.deploy_type;
  const usable = requested
    && (deploy(requested) === "multi_node" || deploy(requested) === "pd_cluster")
    && effectiveCompatibleStrategies(recipe).includes(requested)
    && isStrategySupportedOnHardware(recipe, requested, hwProfile, hwId);
  const key = usable ? requested : recommendStrategy(recipe, hwProfile, 2);
  if (deploy(key) === "pd_cluster") return 2;
  return Math.min(MAX_NODES, Math.max(2, nodesForStrategy(recipe, key, hwProfile?.gpu_count || 8, hwId)));
}

/**
 * Whether a strategy can ever clear its floor here: multi-node scales out to
 * MAX_NODES — as does pd_cluster, whose pools each size themselves node-wise —
 * everything else is stuck with one node's GPUs.
 */
export function isStrategyReachable(recipe, key, deployType, gpusPerNode, gpuId) {
  const scalesOut = deployType === "multi_node" || deployType === "pd_cluster";
  const maxNodes = scalesOut ? MAX_NODES : 1;
  return maxNodes * (gpusPerNode || 8) >= minGpusForStrategy(recipe, key, gpuId);
}

/**
 * Whether the builder should open on multi-node for this hardware: the
 * variant doesn't fit one node, or `strategy_min_gpus` / `strategy_hardware`
 * leave no single-node strategy here while a multi-node one is offered
 * (e.g. an 8-GPU floor on a 4-GPU GB300 tray). Without the second check the
 * Strategy row would show only pd_cluster at Nodes = 1.
 */
export function needsMultiNode(recipe, strategies, hwProfile, variant, hwProfileId) {
  if (!fitsSingleNode(hwProfile, variant, hwProfileId)) return true;
  return !offersDeployType(recipe, strategies, hwProfile, hwProfileId, "single_node")
    && offersDeployType(recipe, strategies, hwProfile, hwProfileId, "multi_node");
}

/**
 * The mirror case: single-node runs here and no multi_node_* strategy is
 * offered on this hardware, so Multi-node would leave only pd_cluster (whose
 * pools size themselves) in the Strategy row.
 */
export function multiNodeUnavailable(recipe, strategies, hwProfile, variant, hwProfileId) {
  return !needsMultiNode(recipe, strategies, hwProfile, variant, hwProfileId)
    && !offersDeployType(recipe, strategies, hwProfile, hwProfileId, "multi_node");
}

/** Whether any offered strategy of `deployType` is supported and reachable here. */
function offersDeployType(recipe, strategies, hwProfile, hwProfileId, deployType) {
  const perNode = hwProfile?.gpu_count || 8;
  return effectiveCompatibleStrategies(recipe).some((s) =>
    strategies?.[s]?.deploy_type === deployType
    && isStrategySupportedOnHardware(recipe, s, hwProfile, hwProfileId)
    && isStrategyReachable(recipe, s, deployType, perNode, hwProfileId));
}

/**
 * PD-cluster pool parallelism modes offered for a recipe, derived from its
 * `compatible_strategies[]`. Each strategy id encodes a parallelism family in
 * its suffix — `*_tp` / `*_tp_pp` → TP, `*_tep` → TEP, `*_dep` → DEP — and the
 * pd_cluster pools reuse that same vocabulary. So a recipe listing
 * single_node_tp + multi_node_tep + multi_node_dep offers TP / TEP / DEP per
 * pool, while a dense model that only lists `*_tp` strategies offers TP alone.
 *
 * Returns an ordered subset of ["tp", "tep", "dep"]; never empty (falls back to
 * ["tp"]). EP modes (tep/dep) are inherently MoE-only, which compatible_strategies
 * already encodes — dense recipes don't list them.
 *
 * `strategy_overrides.pd_cluster.pool_modes: [<mode>, …]` narrows the PD-pool
 * parallelism set INDEPENDENTLY of the serving Strategy row. Use it when a model
 * serves fine standalone under TP/TEP/DEP (so those stay in compatible_strategies)
 * but disaggregated PD should only use a subset — e.g. `pool_modes: [dep]` locks
 * both pools to DEP while the Strategy row keeps offering TP/TEP. Ignored if it
 * would leave no offered mode.
 */
export function pdPoolModes(recipe) {
  const compat = effectiveCompatibleStrategies(recipe);
  const modes = new Set();
  for (const s of compat) {
    if (s === "pd_cluster") continue;
    if (/(?:^|_)dep$/.test(s)) modes.add("dep");
    else if (/(?:^|_)tep$/.test(s)) modes.add("tep");
    else if (/(?:^|_)tp(?:_pp|_dp)?$/.test(s)) modes.add("tp");
  }
  if (modes.size === 0) modes.add("tp");
  let ordered = ["tp", "tep", "dep"].filter((m) => modes.has(m));
  const restrict = recipe?.strategy_overrides?.pd_cluster?.pool_modes;
  if (Array.isArray(restrict) && restrict.length) {
    const allow = new Set(restrict);
    const narrowed = ordered.filter((m) => allow.has(m));
    if (narrowed.length) ordered = narrowed;
  }
  return ordered;
}

/**
 * A PD pool's declared `strategy_overrides.pd_cluster.<role>.<key>`: a bare
 * value or a hardware-keyed map (e.g. `{ default: tp, gb300: dep }`).
 */
export function pdRoleValue(recipe, role, key, hwProfile, hwProfileId) {
  const raw = recipe?.strategy_overrides?.pd_cluster?.[role]?.[key];
  return raw && typeof raw === "object" ? parallelSizeForHardware(raw, hwProfile, hwProfileId) : raw;
}

export function fixedPdRoleMode(recipe, role, hwProfile, hwProfileId) {
  const dp = pdRoleValue(recipe, role, "dp", hwProfile, hwProfileId);
  if (dp == null) return null;
  const mode = pdRoleValue(recipe, role, "parallelism", hwProfile, hwProfileId);
  return mode ?? (dp > 1 ? "dep" : "tp");
}

// The first choice is the fallback for a stale shared link or builder pick.
// PCP and independent instances pin the router and connector. Plain DP supports the
// native router when the preset selects the Ascend router.
export function pdLayoutRouters(recipe, hwProfile, hwProfileId, select, requiredTransfer, preset) {
  const routers = ascendPdRouters(preset, hwProfile);
  if (routers.length && (preset.supported_pd_routers || select?.pd_router === "motor")) return routers;
  if (requiredTransfer) return [requiredTransfer.router];
  if (!["prefill", "decode"].some((role) => pdRoleValue(recipe, role, "dp", hwProfile, hwProfileId) != null)) return null;
  return hwProfile?.brand === "Huawei" && select?.pd_router === "ascend" ? ["ascend", "vllm"] : ["vllm"];
}

export const NATIVE_PD_PCP_KV_OFFLOAD_REASON =
  "KV offload is unavailable for native PCP with NIXL until the combined configuration is validated.";

// Keep the preset's worker launch and KV protocol together across UI and URL selections.
export function pdPcpDeployment(recipe, hwProfile, hwProfileId, select) {
  if (!(pdRoleValue(recipe, "prefill", "pcp", hwProfile, hwProfileId) > 1)) return null;
  const router = select?.pd_router || "vllm";
  const connector = select?.pd_connector || "nixl";
  if (router === "vllm" && connector === "nixl") return { router, connector, offloadReason: NATIVE_PD_PCP_KV_OFFLOAD_REASON };
  if (["ascend", "motor"].includes(router) && connector === "mooncake_ascend" && hwProfile?.brand === "Huawei") {
    const prefillMode = fixedPdRoleMode(recipe, "prefill", hwProfile, hwProfileId)
      ?? pdRoleValue(recipe, "prefill", "parallelism", hwProfile, hwProfileId) ?? "dep";
    return { router: "ascend", connector, prefillMode, offloadReason: "Ascend PCP uses the preset's Mooncake transfer configuration. Additional KV offload is unavailable." };
  }
  return null;
}

/**
 * TP width per DP rank of one PD pool (used when parallelism=dep): the
 * recipe's `strategy_overrides.pd_cluster.<role>.tp` (a number or a
 * hardware-keyed map) > the strategy YAML's role `tp`, or undefined.
 */
export function pdRoleTp(recipe, strategy, role, hwProfile, hwProfileId) {
  return pdRoleValue(recipe, role, "tp", hwProfile, hwProfileId) ?? strategy?.[role]?.tp;
}

/** Default node count of one PD pool, or undefined when the recipe sets none. */
export function pdRoleNodes(recipe, role, hwProfile, hwProfileId) {
  const n = pdRoleValue(recipe, role, "nodes", hwProfile, hwProfileId);
  return typeof n === "number" ? n : undefined;
}

// Size a dedicated role with the VRAM available on its selected devices.
// An authored node count takes precedence over this estimate.
export function pdPoolDefaultNodes(recipe, role, hwProfile, hwId, variant, devices) {
  const nodes = pdRoleNodes(recipe, role, hwProfile, hwId);
  if (nodes != null) return nodes;
  const fraction = devices?.length && hwProfile?.gpu_count ? devices.length / hwProfile.gpu_count : 1;
  const nodeVram = (hwProfile?.vram_gb || 0) * fraction;
  return nodeVram > 0 ? Math.max(1, Math.ceil(variantVramMinimumGb(variant, hwId) / nodeVram)) : 1;
}

/**
 * The PD strategy's KV transfer connector key (strategies/pd_cluster.yaml
 * `connectors`): the requested one when it exists, else the `default: true`
 * entry, else the first. null when the strategy declares none.
 */
export function pdConnectorKey(strategy, requested) {
  const connectors = strategy?.connectors || {};
  if (requested && connectors[requested]) return requested;
  const keys = Object.keys(connectors);
  return keys.find((k) => connectors[k]?.default) ?? keys[0] ?? null;
}

/** Ascend PD is opt-in through the active, hardware/variant-scoped preset. */
export function ascendPdUnavailableReason(strategy, hwProfile, select, field) {
  if (strategy?.deploy_type !== "pd_cluster" || !isDynamoSupportedOnHardware(strategy.ascend, hwProfile)) {
    return "Ascend PD requires Ascend hardware and PD disaggregation.";
  }
  const keys = field === "pd_router" ? ["ascend", "motor"] : ["mooncake_ascend"];
  if (!keys.includes(select?.[field])) {
    return `Select a model preset that explicitly configures ${field === "pd_router" ? "Ascend Router" : "Mooncake (Ascend)"} for this hardware and variant.`;
  }
  return null;
}

/**
 * Why a PD KV transfer connector can't run on this hardware behind this PD
 * router, or null. `brands` gates hardware (MoRI-IO is ROCm only); `routers`
 * lists the PD routers that speak it (absent = vLLM Router only).
 */
export function pdConnectorUnavailableReason(connector, hwProfile, router = "vllm") {
  if (!connector) return "Unknown KV transfer connector.";
  const name = connector.display_name || "This connector";
  if (connector.brands?.length && !connector.brands.includes(hwProfile?.brand)) {
    return `${name} needs ${connector.brands.join(" / ")} hardware.`;
  }
  const routers = connector.routers || ["vllm"];
  if (!routers.includes(router)) {
    const label = { vllm: "vLLM Router", dynamo: "Dynamo", smg: "SMG", ascend: "Ascend Router", motor: "MindIE Motor Coordinator" };
    return `${name} works behind ${routers.map((r) => label[r] || r).join(" or ")} only.`;
  }
  return null;
}

// A KV tier composed with the transfer connector, in the shape vLLM's
// MultiConnector takes (the transfer connector first).
function multiConnector(connectors) {
  return { kv_connector: "MultiConnector", kv_role: "kv_both", kv_connector_extra_config: { connectors: connectors.filter(Boolean) } };
}

function rawTransferConfigOf(args) {
  const i = args.lastIndexOf("--kv-transfer-config");
  if (i < 0) return null;
  try {
    return JSON.parse(args[i + 1]);
  } catch {
    return null;
  }
}

// A MultiConnector uses its first child for PD transfer.
function primaryTransferConfig(config) {
  return config?.kv_connector === "MultiConnector" ? config.kv_connector_extra_config?.connectors?.[0] : config;
}

function transferConnectorOf(args) {
  return primaryTransferConfig(rawTransferConfigOf(args))?.kv_connector ?? null;
}

export class IncompatibleDecodeTp extends RangeError {}

export class IncompatiblePdNodeCount extends RangeError {
  constructor(role, authoredNodes, message) {
    super(`PD ${role}: ${message}`);
    this.role = role;
    this.authoredNodes = authoredNodes;
  }
}

function ascendPcpTransfer(args, role) {
  const config = rawTransferConfigOf(args);
  if (config?.kv_connector !== "MultiConnector") return config;

  const children = config.kv_connector_extra_config?.connectors;
  const transfer = primaryTransferConfig(config);
  const decodeOffload = role === "decode" && children?.length === 2
    && children[1]?.kv_connector === "PreemptOffloadConnector";
  if (!Array.isArray(children) || transfer?.kv_connector !== "MooncakeConnectorV2"
      || (children.length !== 1 && !decodeOffload)) {
    throw new RangeError(`PD ${role}: Ascend PCP MultiConnector requires MooncakeConnectorV2 first, with only an optional PreemptOffloadConnector on Decode.`);
  }
  const kvRole = role === "prefill" ? "kv_producer" : "kv_consumer";
  if (config.kv_role !== kvRole || children.some((child) => child.kv_role !== kvRole)) {
    throw new RangeError(`PD ${role}: MultiConnector and its children require kv_role=${kvRole}.`);
  }
  return transfer;
}

// Check both roles' transfer connectors after all role/preset edits.
function validateAscendPcp(prefillArgs, decodeArgs, prefill, decode) {
  const p = ascendPcpTransfer(prefillArgs, "prefill");
  const d = ascendPcpTransfer(decodeArgs, "decode");
  const connector = p?.kv_connector;
  const hybrid = connector === "MooncakeHybridConnector";
  if ((!hybrid && connector !== "MooncakeConnectorV2") || d?.kv_connector !== connector) {
    throw new RangeError("PD prefill: Ascend PCP requires matching MooncakeConnectorV2 or direct MooncakeHybridConnector workers.");
  }
  if (hybrid && prefill.pp > 1) throw new RangeError(`PD prefill: ${connector} cannot combine PP and PCP.`);
  if (hybrid && decode.pp > 1) throw new RangeError(`PD decode: ${connector} requires PP=1.`);
  if (hybrid && prefill.tp < decode.tp) throw new IncompatibleDecodeTp(`PD prefill: ${connector} requires Prefill TP >= Decode TP.`);
  for (const [role, args, config, kvRole] of [
    ["prefill", prefillArgs, p, "kv_producer"], ["decode", decodeArgs, d, "kv_consumer"],
  ]) {
    if (config.kv_role !== kvRole) throw new RangeError(`PD ${role}: ${connector} requires kv_role=${kvRole} on this pool.`);
    if (hybrid && Number(lastFlagValue(args, "--decode-context-parallel-size") ?? 1) !== 1) {
      throw new RangeError(`PD ${role}: ${connector} requires DCP=1.`);
    }
    for (const [peer, meta] of [["prefill", prefill], ["decode", decode]]) {
      const layout = config.kv_connector_extra_config?.[peer];
      if (layout?.dp_size !== meta.dpSize || layout?.tp_size !== meta.tp || (layout.pp_size ?? 1) !== meta.pp) {
        throw new RangeError(`PD ${role}: ${connector} ${peer} dp_size, tp_size and pp_size must match the role topology.`);
      }
    }
  }
}

// Resolve Mooncake's peer metadata after the DCP selector applies its final
// CLI value, so launched workers and the connector agree on all axes.
function withMooncakeTopology(args, topology, label, dcpOverride) {
  const config = rawTransferConfigOf(args);
  const transfer = primaryTransferConfig(config);
  if (transfer?.kv_connector !== "MooncakeConnectorV2") return args;
  const extra = transfer.kv_connector_extra_config ?? {};
  for (const [peer, layout] of Object.entries(topology)) {
    const current = extra[peer] ?? {};
    for (const [key, value] of Object.entries(layout)) {
      if (current[key] != null && current[key] !== value && !(key === "dcp_size" && dcpOverride)) {
        throw new RangeError(`PD ${label}: MooncakeConnectorV2 ${peer} ${key} must match the role topology.`);
      }
    }
    extra[peer] = { ...current, ...layout };
  }
  transfer.kv_connector_extra_config = extra;
  const result = [...args];
  result[result.lastIndexOf("--kv-transfer-config") + 1] = JSON.stringify(config);
  return result;
}

// The upstream NIXL connector exposes the producer's replicated PCP KV once,
// or every DCP shard when TP1 and DCP spans the entire PCP group.
function validateNixlPcp(prefillArgs, decodeArgs, prefill, decode) {
  for (const [role, args, roles] of [
    ["prefill", prefillArgs, ["kv_producer"]],
    ["decode", decodeArgs, ["kv_consumer", "kv_both"]],
  ]) {
    const config = rawTransferConfigOf(args);
    if (config?.kv_connector !== "NixlConnector" || !roles.includes(config.kv_role)) {
      throw new RangeError(`PD ${role}: native PCP requires NixlConnector with kv_role=${roles.join(" or ")}.`);
    }
    if (config.kv_connector_extra_config?.bidirectional_kv_xfer) {
      throw new RangeError(`PD ${role}: NIXL PCP does not support bidirectional KV transfer.`);
    }
  }
  const pDcp = Number(lastFlagValue(prefillArgs, "--decode-context-parallel-size") ?? 1);
  const dDcp = Number(lastFlagValue(decodeArgs, "--decode-context-parallel-size") ?? 1);
  if (![pDcp, dDcp].every((size) => Number.isInteger(size) && size > 0) || decode.tp % dDcp !== 0) {
    throw new RangeError("PD pools require positive integer DCP sizes, with Decode DCP dividing Decode TP.");
  }
  if (pDcp > 1 && (prefill.tp !== 1 || pDcp !== prefill.pcp)) {
    throw new RangeError("PD prefill: NIXL PCP with DCP > 1 requires TP1 and DCP equal to PCP.");
  }
  if (pDcp > 1 && (lastFlagValue(prefillArgs, "--dcp-comm-backend") ?? "ag_rs") !== "ag_rs") {
    throw new RangeError("PD prefill: native PCP with DCP > 1 requires the ag_rs DCP communication backend.");
  }
  if (pDcp === 1 && dDcp > 1) {
    throw new RangeError("PD decode: NIXL cannot receive replicated PCP KV with DCP > 1.");
  }
  const transferTp = Math.max(prefill.tp, pDcp);
  if (Math.max(transferTp, decode.tp) % Math.min(transferTp, decode.tp) !== 0 ||
      Math.max(pDcp, dDcp) % Math.min(pDcp, dDcp) !== 0) {
    throw new RangeError("PD pools require NIXL transfer TP and DCP sizes that divide one another.");
  }
}

// Devices one data-parallel replica of `args` occupies on a node.
function replicaDevicesPerNode(args, hwProfile) {
  const perNode = typeof hwProfile?.gpu_count === "number" ? hwProfile.gpu_count : 1;
  const width = [["--tensor-parallel-size", "-tp"], ["--pipeline-parallel-size", "-pp"], ["--prefill-context-parallel-size", "-pcp"]]
    .reduce((n, flags) => n * lastIntFlagOf(args, flags, 1), 1);
  return Math.min(width, perNode);
}

// lastIntFlag over a flag's aliases: the last occurrence of any of them wins.
function lastIntFlagOf(args, flags, fallback) {
  const at = (f) => args.findLastIndex((t) => t === f || (typeof t === "string" && t.startsWith(`${f}=`)));
  const last = flags.reduce((best, f) => (at(f) > at(best) ? f : best));
  return lastIntFlag(args, last, fallback);
}

function mergeObjects(base, over) {
  if (!over || typeof over !== "object" || Array.isArray(over)) return over === undefined ? base : over;
  const out = { ...(base && typeof base === "object" && !Array.isArray(base) ? base : {}) };
  for (const [k, v] of Object.entries(over)) out[k] = mergeObjects(out[k], v);
  return out;
}

// A feature's `kv_connector`, deep-merged with its hardware override's
// `kv_connector`, with each `replica_scaled` key (a dotted path) set to its
// per-device amount times the devices one replica of `args` uses.
function featureConnector(feat, args, hwProfile, hwProfileId) {
  const override = hardwareKeyedValue(feat.hardware_overrides, hwProfile, hwProfileId)?.kv_connector;
  const config = mergeObjects(structuredClone(feat.kv_connector), override);
  const devices = replicaDevicesPerNode(args, hwProfile);
  for (const [path, perDevice] of Object.entries(feat.replica_scaled || {})) {
    const keys = path.split(".");
    const parent = keys.slice(0, -1).reduce((o, k) => (o[k] ??= {}), config);
    parent[keys.at(-1)] = perDevice * devices;
  }
  return config;
}

// `base` (a command's --kv-transfer-config, or null) with feature connectors
// added: alone when there is no base, else as MultiConnector children after a
// PD transfer connector (the first child) and before any other connector.
function withFeatureConnectors(base, connectors, pd) {
  if (!base) return connectors.length === 1 ? connectors[0] : multiConnector(connectors);
  const multi = base.kv_connector === "MultiConnector" ? structuredClone(base) : multiConnector([base]);
  const children = multi.kv_connector_extra_config.connectors;
  children.splice(pd ? 1 : 0, 0, ...connectors);
  return multi;
}

// A KV-offload option's --kv-transfer-config as an object, to compose it.
function kvOptionConfig(option) {
  const args = option?.args || [];
  const i = args.lastIndexOf("--kv-transfer-config");
  return i >= 0 ? JSON.parse(args[i + 1]) : null;
}

/**
 * Default parallelism of one PD pool: recipe override → strategy YAML → "tp".
 * Not snapped to pdPoolModes; callers do that.
 */
export function pdRoleParallelism(recipe, strategy, role, hwProfile, hwProfileId) {
  return fixedPdRoleMode(recipe, role, hwProfile, hwProfileId) || pdRoleValue(recipe, role, "parallelism", hwProfile, hwProfileId)
    || strategy?.[role]?.parallelism || "tp";
}

export function effectivePdPreset(raw, point, recipe, pdStrategy, hwProfile, hwId) {
  return effectivePreset(raw, point,
    (role) => pdRoleParallelism(recipe, pdStrategy, role, hwProfile, hwId), hwProfile?.gpu_count);
}

/**
 * Precision → allowed hardware constraint.
 * NVFP4 needs NVIDIA Blackwell or newer (sm_100+, so Rubin too) by default. A
 * variant can override this when its runtime provides a fallback (for example,
 * on-the-fly BF16 dequantization on Hopper). FP4 generic is the same in practice.
 * AWQ/GPTQ/INT quants run on most NVIDIA+AMD hardware.
 */
const PRECISION_HARDWARE_CONSTRAINTS = {
  nvfp4: { brand: "NVIDIA", generation: ["blackwell", "rubin"] },
  fp4: { brand: "NVIDIA", generation: ["blackwell", "rubin"] },
};

function precisionHardwareConstraint(variant) {
  return variant?.precision_hardware || PRECISION_HARDWARE_CONSTRAINTS[variant?.precision];
}

function matchesConstraint(profile, constraint) {
  if (!constraint) return true;
  if (constraint.brand && profile.brand !== constraint.brand) return false;
  if (constraint.generation) {
    const profileGen = profile.generation || profile.gpu_generation;
    const gens = [profileGen].flat();
    if (![constraint.generation].flat().some((g) => gens.includes(g))) return false;
  }
  return true;
}

/**
 * Check whether a hardware profile is compatible with a variant based on
 * precision constraints (e.g., NVFP4 requires Blackwell by default). Does NOT
 * check VRAM.
 */
export function isPrecisionCompatible(profile, variant) {
  const constraint = precisionHardwareConstraint(variant);
  return matchesConstraint(profile, constraint);
}

const ACCELERATOR_UNIT_BY_GENERATION = Object.freeze({
  cpu: "CPU",
  hcu: "HCU",
  npu: "NPU",
  tpu: "TPU",
  ppu: "PPU",
});

/** Unit for a hardware profile's memory and device-count labels. */
export function acceleratorUnit(profile) {
  const generation = String(profile?.generation || "").toLowerCase();
  return ACCELERATOR_UNIT_BY_GENERATION[generation] || "GPU";
}

/**
 * Recipe-level hardware opt-out: author marked `meta.hardware.<id>: unsupported`
 * because the model is known not to run on that GPU. Absence = silent default
 * (assumed to work); `verified` = positively tested (separate signal).
 */
export function isHardwareSupported(recipe, hwId) {
  return recipe?.meta?.hardware?.[hwId] !== "unsupported";
}

/**
 * Variant-level hardware selectors. Entries may be exact profile ids or
 * `arch:<compute_arch>`. Profiles with `requires_variant_opt_in` need an explicit
 * match; otherwise a missing/empty list inherits normal precision compatibility.
 * Architecture selectors admit future profiles with the same GPU ISA without
 * confusing data-center Blackwell (SM100/SM103) with workstation SM120/SM121.
 */
export function isVariantHardwareSupported(variant, hwId, profile = null) {
  const supported = variant?.supported_hardware;
  if (!Array.isArray(supported) || supported.length === 0) return !profile?.requires_variant_opt_in;
  return supported.some((entry) => {
    if (entry === hwId) return true;
    if (!profile) return false;
    if (entry.startsWith("arch:")) return profile.compute_arch === entry.slice(5);
    return false;
  });
}

/**
 * A feature with a `modes` map is single-select ("pick one of N") rather than a
 * boolean toggle — e.g. `spec_decoding` offering MTP / DFlash / DSpark. This
 * returns which mode is active by default when the feature is turned on:
 * `default_mode` if it names a real mode, else the first declared mode.
 * Returns undefined for plain boolean features (no `modes`).
 */
export function defaultModeFor(feature) {
  if (!feature?.modes || typeof feature.modes !== "object") return undefined;
  const keys = Object.keys(feature.modes);
  if (feature.default_mode && keys.includes(feature.default_mode)) return feature.default_mode;
  return keys[0];
}

/**
 * Whether a single mode may run on a given hardware profile. A mode can gate
 * itself with a `hardware` map in the schema's hardware keyspace; the most
 * specific key wins (exact id > `arch:<compute_arch>` > generation > brand >
 * `default`), and `unsupported` disables it (e.g. a DFlash draft checkpoint
 * that only ships for Blackwell). Absence = runs everywhere.
 */
export function isModeSupported(mode, hwProfile, hwId) {
  const hw = mode?.hardware;
  if (!hw || typeof hw !== "object") return true;
  const state = (hwId != null ? hw[hwId] : undefined)
    ?? (hwProfile?.compute_arch ? hw[`arch:${hwProfile.compute_arch}`] : undefined)
    ?? hardwareKeyedValue(hw, hwProfile, hwId);
  return state !== "unsupported";
}

/**
 * Same tri-state gate for a whole feature (not just one mode): a feature may
 * declare `hardware: { <gen_or_gpu_id>: unsupported }` when its path doesn't
 * exist on that hardware (e.g. a CUDA-only fused decode path on TPU). Gates
 * both the emitted args/env and the Features-row pill.
 */
export function isFeatureSupportedOnHardware(feat, hwProfile, hwId) {
  return isModeSupported(feat, hwProfile, hwId);
}

/**
 * Whether a mode is available on a given variant. A mode may restrict itself to
 * specific checkpoints with `variants: [<variant_key>, ...]` — e.g. the dspark
 * method only exists on the fused DSpark checkpoint, so FP8/NVFP4 offer MTP
 * only. Absence of `variants` = available on every variant.
 */
export function isModeAllowedForVariant(mode, variantKey) {
  const allow = mode?.variants;
  return !Array.isArray(allow) || allow.length === 0 || allow.includes(variantKey);
}

/**
 * Whether a feature is available under a given strategy. A feature may restrict
 * itself with `strategies: [<strategy_id>, ...]` when its args collide with a
 * strategy's own flags or its setup doesn't generalize — e.g. an offloading
 * feature whose --kv-transfer-config would clobber pd_cluster's NixlConnector
 * config (features emit last, so last-wins dedupe would win), or whose
 * companion server is node-local. Absence of `strategies` = every strategy.
 */
export function isFeatureAllowedForStrategy(feature, strategyName) {
  const allow = feature?.strategies;
  return !Array.isArray(allow) || allow.length === 0 || allow.includes(strategyName);
}

/**
 * Strategy-level opt-out from the whole KV Offload row (`kv_offload: false` in
 * strategies/*.yaml): set it when a strategy already fronts its own ranks with
 * a router that a Mooncake shell would replace.
 */
export function strategyAllowsKvOffload(strategy) {
  return strategy?.kv_offload !== false;
}

/**
 * Whether a composing KV-offload option (taxonomy.kv_offload.*) may run under
 * a strategy. Two layers: kv_store_lb is excluded for every option, and
 * pd_cluster for every option without `pd.roles` (both own
 * --kv-transfer-config; a plain option would overwrite it), and an option may
 * further restrict itself with a `strategies` allowlist (e.g. LMCache's
 * node-local MP server rules out multi-node engines).
 */
export function isKvOffloadAllowedForStrategy(option, strategyName, strategy) {
  if (!option) return false;
  if (!strategyAllowsKvOffload(strategy)) return false;
  // Under PD only an option that names the roles it joins (`pd.roles`) composes,
  // as a tier beside each role's transfer connector.
  if (strategy?.deploy_type === "pd_cluster") return !!option.pd?.roles?.length;
  if (strategy?.deploy_type === "kv_store_lb") return false;
  const allow = option.strategies;
  return !Array.isArray(allow) || allow.length === 0 || allow.includes(strategyName);
}

/**
 * Recipe gate: a fixed pool requires its own qualified preset. Other
 * opt-in options require a verified entry in kv_offload_support.
 */
export function isKvOffloadSupportedForRecipe(option, optionKey, recipe) {
  if (!option) return false;
  const support = recipe?.kv_offload_support?.[optionKey];
  if (support === "unsupported") return false;
  if (option.requires_pool_preset) return Object.values(recipe?.presets || {})
    .some((p) => (p.pd_launch || p.single_engine_pool) && p.select?.kv_offload === optionKey);
  return option.requires_opt_in ? support === "verified" : true;
}

/**
 * Hardware gate: option `brands` allowlist (absent = every brand), then an
 * optional `hardware` map in the variant-`tp` keyspace (exact id > generation
 * > brand > `default`) where `unsupported` opts specific hardware out — e.g.
 * an option that needs an x86 Xeon host excluding Grace-based NVIDIA nodes.
 */
export function isKvOffloadBrandSupported(option, hwProfile, hwProfileId = null) {
  const allow = option?.brands;
  if ((!Array.isArray(allow) || allow.length === 0) && hwProfile?.requires_kv_offload_opt_in) return false;
  if (Array.isArray(allow) && allow.length > 0 && !allow.includes(hwProfile?.brand)) return false;
  return hardwareKeyedValue(option?.hardware, hwProfile, hwProfileId) !== "unsupported";
}

/**
 * The option as it applies to one hardware: `hardware_overrides` (variant-`tp`
 * keyspace — exact id > generation > brand > `default`) replaces any top-level
 * key (`install`, `args`, `description`, `setup`, `docs_url`, …) and merges
 * into `env`. Lets one option carry per-platform builds (e.g. IAXL's CPU vs
 * CUDA extension) on one pill.
 */
export function resolveKvOffloadOption(option, hwProfile, hwProfileId = null) {
  const ov = option && hardwareKeyedValue(option.hardware_overrides, hwProfile, hwProfileId);
  if (!ov) return option;
  const { env, ...rest } = ov;
  return { ...option, ...rest, ...(env ? { env: { ...(option.env || {}), ...env } } : {}) };
}

/**
 * An option's `install` as extra-install steps `[{ note?, command, optional? }]`
 * — the shape of a recipe's `dependencies`. Accepts a bare command string
 * (one unnoted step) or a list of strings / step objects; empty = none.
 */
export function kvOffloadInstallSteps(option) {
  const raw = option?.install;
  if (!raw) return [];
  return (Array.isArray(raw) ? raw : [raw])
    .map((s) => (typeof s === "string" ? { command: s } : { ...s }))
    .filter((s) => s.command)
    .map((s) => ({ ...s, command: String(s.command).trimEnd() }));
}

/**
 * Whether the pip install path exists for this recipe on this hardware:
 * recipe-wide `model.install.pip: false`, a per-GPU `install.pip: false`
 * (variant or recipe `hardware_overrides`), or a backend with no pip wheel
 * (TPU, XPU) hide it, unless this hardware's install block names its own pip
 * command, which is more specific than all of those. Shared by the builder's
 * install tabs and the KV Offload gate below.
 */
export function isPipInstallAvailable(recipe, variant, hwProfile, hwProfileId) {
  const hwInstall = hardwareInstall(recipe, variant, hwProfile, hwProfileId);
  if (hwPipOverride(hwInstall)) return true;
  return !(resolveInstall(recipe, variant).pip === false
    || hwInstall?.pip === false
    || hwProfile?.generation === "tpu"
    || hwProfile?.generation === "xpu");
}

export function hubPipInstall(recipe, variant, hwProfile, hwId, taxonomy) {
  const hub = taxonomy.model_hubs?.[variant?.hub];
  return hub?.install && isPipInstallAvailable(recipe, variant, hwProfile, hwId)
    ? { command: hub.install, note: `${hub.label} client` } : null;
}

/**
 * Install-path gate: an option no published image carries (`docker: false`)
 * runs only from a pip install, so it is unavailable where pip isn't — e.g. a
 * Docker-only recipe would otherwise get `docker run` on a stock image with
 * the connector flags and none of the option's setup or install steps.
 */
export function isKvOffloadInstallable(option, recipe, variant, hwProfile, hwProfileId) {
  return option?.docker !== false || isPipInstallAvailable(recipe, variant, hwProfile, hwProfileId);
}

/**
 * Taxonomy check for the keys only single-node rendering honours: `setup`
 * and `{tp_size}` (in `env`) are applied on the single-node path alone, so an
 * option using them anywhere (top level or a `hardware_overrides` entry) must
 * list only single-node `strategies` and carry no `pd` block — otherwise a
 * multi-node or PD command would lose its setup and export a literal
 * `{tp_size}`. A `setup` must also end in a command, not a comment: synthesis
 * chains its last line to `vllm serve` with `&&`. Returns error strings.
 */
export function kvOffloadOptionErrors(taxonomy, strategies) {
  const errors = [];
  for (const [key, opt] of Object.entries(taxonomy?.kv_offload || {})) {
    const layers = [opt, ...Object.values(opt?.hardware_overrides || {})];
    const usesSetup = layers.some((o) => o?.setup);
    const usesTp = layers.some((o) => Object.values(o?.env || {}).some((v) => String(v).includes("{tp_size}")));
    if (!usesSetup && !usesTp) continue;
    const what = [usesSetup && "`setup`", usesTp && "`{tp_size}`"].filter(Boolean).join(" and ");
    const allowed = opt.strategies;
    if (!Array.isArray(allowed) || allowed.length === 0
        || allowed.some((s) => strategies?.[s]?.deploy_type !== "single_node")) {
      errors.push(`kv_offload.${key}: ${what} only render on single-node strategies; list only single-node strategies under \`strategies\``);
    }
    if (opt.pd) errors.push(`kv_offload.${key}: ${what} don't render under pd_cluster; drop the \`pd\` block`);
    for (const o of layers) {
      const last = String(o?.setup || "").trimEnd().split("\n").pop()?.trim() || "";
      if (o?.setup && (last === "" || last.startsWith("#"))) {
        errors.push(`kv_offload.${key}: \`setup\` must end with a command (its last line is chained to vllm serve with &&)`);
      }
    }
  }
  return errors;
}

/**
 * The effective mode key for a (feature, variant, hardware, user-selection)
 * tuple — the single source of truth shared by the command emitter and the UI.
 * Only considers modes allowed on this variant + hardware, then prefers, in
 * order: the user's explicit pick, the variant's `default_modes[featureKey]`,
 * the feature's `default_mode`, else the first allowed mode. Returns undefined
 * when the feature has no modes or none are allowed here.
 */
export function resolveModeKey(feature, featureKey, variantObj, variantKey, hwProfile, hwId, selectedMode) {
  if (!feature?.modes || typeof feature.modes !== "object") return undefined;
  const allowed = Object.keys(feature.modes).filter(
    (k) => isModeAllowedForVariant(feature.modes[k], variantKey)
      && isModeSupported(feature.modes[k], hwProfile, hwId)
  );
  if (allowed.length === 0) return undefined;
  for (const c of [selectedMode, variantObj?.default_modes?.[featureKey], feature.default_mode]) {
    if (c && allowed.includes(c)) return c;
  }
  return allowed[0];
}

// The hardware list and default picker predate variant keys. Callers with a
// key should pass it explicitly (two YAML variants can alias the same object).
function compatibleHardware(recipe, key, variant, id, profile) {
  if (recipe?.meta?.supported_variants?.[id]) {
    key ??= Object.keys(recipe.variants).find((k) => recipe.variants[k] === variant);
    return !variantUnavailableReason(recipe, key, id, profile);
  }
  return isPrecisionCompatible(profile, variant)
    && isHardwareSupported(recipe, id)
    && isVariantHardwareSupported(variant, id, profile);
}

export function listCompatibleHardware(hwProfiles, variant, recipe, variantKey) {
  return Object.entries(hwProfiles)
    .filter(([id, p]) => compatibleHardware(recipe, variantKey, variant, id, p))
    .map(([id]) => id);
}

/**
 * GPU-resident VRAM the fit check uses for this (variant × hardware) pair.
 * `variants.<key>.vram_minimum_gb` is the full-weight footprint. An exact-GPU
 * `hardware_overrides.<gpu_id>.vram_minimum_gb` replaces it when a recipe
 * documents a smaller on-device budget — typically CPU weight offload on a
 * unified-memory workstation. Taxonomy `vram_gb` stays physical HBM; other
 * recipes are unaffected.
 */
export function variantVramMinimumGb(variant, hwProfileId = null) {
  const override = hwProfileId
    ? variant?.hardware_overrides?.[hwProfileId]?.vram_minimum_gb
    : undefined;
  if (typeof override === "number" && override > 0) return override;
  return variant?.vram_minimum_gb || 0;
}

/**
 * Single-node fit check: strategies bound to one node (TP, TEP, DEP) shard
 * weights across that node's GPUs and can't scale VRAM further. Returns false
 * when the variant's effective `vram_minimum_gb` exceeds the node's `vram_gb`.
 * Missing size info → treat as fit (don't block on incomplete metadata).
 */
export function fitsSingleNode(hwProfile, variant, hwProfileId = null) {
  const nodeVram = typeof hwProfile?.vram_gb === "number" ? hwProfile.vram_gb : 0;
  const modelVram = variantVramMinimumGb(variant, hwProfileId);
  if (modelVram <= 0 || nodeVram <= 0) return true;
  return modelVram <= nodeVram;
}

/**
 * Whether a hardware profile can scale VRAM by adding nodes. Defaults to true;
 * single-GPU desktop workstations (e.g. DGX Station) set `scalable: false` in
 * the taxonomy because they can't be clustered into a multi-node deployment.
 * On non-scalable hardware VRAM becomes a hard constraint — a variant that
 * doesn't fit one box has nowhere to grow.
 *
 * NB: the pre-existing `multi_node: false` on every profile is unrelated dead
 * metadata (it's false everywhere) — don't conflate it with scalability.
 */
export function isHardwareScalable(hwProfile) {
  return hwProfile?.scalable !== false;
}

/**
 * Mooncake's transfer engine ships CUDA and ROCm builds only, so the KV-store
 * deployments are limited to NVIDIA/AMD GPUs — CPU (Intel Xeon) and TPU
 * (Google) backends have no wheel and no RDMA GPU-transfer path. Shared by
 * the UI's Mooncake pill gate and the JSON API's kv-rendering filter.
 */
export function isKvStoreBrandSupported(hwProfile) {
  return hwProfile?.brand === "NVIDIA" || hwProfile?.brand === "AMD";
}

/**
 * A variant is runnable on a hardware profile when it's precision-compatible
 * and either the hardware can scale out (multi-node supplies more VRAM) or the
 * weights already fit single-node. Used to disable variant pills on
 * non-scalable hardware where the variant has nowhere to shard.
 */
export function variantRunsOnHardware(hwProfile, variant, hwId = null) {
  if (!isPrecisionCompatible(hwProfile, variant)) return false;
  if (hwId && !isVariantHardwareSupported(variant, hwId, hwProfile)) return false;
  if (isHardwareScalable(hwProfile)) return true;
  return fitsSingleNode(hwProfile, variant, hwId);
}

// A hardware's list narrows the existing constraints. It can never grant
// access to a restricted profile or override the checkpoint's own selectors.
export function variantUnavailableReason(recipe, key, hwId, profile) {
  const variant = recipe.variants?.[key];
  if (!variant || !Object.hasOwn(recipe.variants, key)) return `Unknown variant "${key}".`;
  if (!profile || !isHardwareSupported(recipe, hwId)
      || (profile.restricted && !(hwId in (recipe.meta?.hardware || {})))) {
    return `Hardware "${hwId}" is unavailable for this recipe.`;
  }
  const allowed = recipe.meta?.supported_variants?.[hwId];
  if (Array.isArray(allowed) && !allowed.includes(key)) return `Variant "${key}" is not supported on ${hwId}.`;
  if (!variantRunsOnHardware(profile, variant, hwId)) {
    const why = !isPrecisionCompatible(profile, variant) ? "precision"
      : !isVariantHardwareSupported(variant, hwId, profile) ? "supported_hardware" : "insufficient memory";
    return `Variant "${key}" is incompatible with ${hwId} (${why}).`;
  }
  return null;
}

function checkVariant(recipe, key, hwId, profile) {
  if (!recipe?.meta?.supported_variants?.[hwId]) return;
  const reason = variantUnavailableReason(recipe, key, hwId, profile);
  if (reason) throw new RangeError(reason);
}

/**
 * For non-scalable hardware: pick the best variant that actually runs on it —
 * precision-compatible and single-node-fitting, preferring the
 * largest-footprint (highest fidelity) among those that fit. Returns a variant
 * key, or null when nothing fits. Used to auto-fall off an oversized variant
 * (e.g. BF16 → FP8) when the user selects a single-GPU workstation.
 * `meta.default_variant` (variant-`tp` keyspace) names the author's pick for a
 * hardware and wins whenever that variant runs there.
 */
export function pickFittingVariant(recipe, hwProfile, hwId = null) {
  const preferred = hardwareKeyedValue(recipe.meta?.default_variant, hwProfile, hwId);
  const fits = (key) => recipe.meta?.supported_variants?.[hwId]
    ? !variantUnavailableReason(recipe, key, hwId, hwProfile)
    : variantRunsOnHardware(hwProfile, recipe.variants[key], hwId);
  if (preferred && recipe.variants?.[preferred] && fits(preferred)) return preferred;
  const fitting = Object.entries(recipe.variants || {}).filter(([key]) => fits(key));
  if (!fitting.length) return null;
  // Prefer highest-fidelity among those that fit: original footprint, not the
  // GPU-resident override (an offloaded 558 GB NVFP4 still outranks a 24 GB
  // native that also happens to fit the box).
  fitting.sort((a, b) => (b[1].vram_minimum_gb || 0) - (a[1].vram_minimum_gb || 0));
  return fitting[0][0];
}

// Hardware links honor author recommendations and retain a runnable default.
// Explicit checkpoint URLs retain their requested identity. A link naming a
// preset (`?preset=`) without `?variant=` opens on a variant that preset
// covers: the builder leaves `variant=default` out of the URL, so without
// this a hardware's `meta.default_variant` would replace the preset's own
// checkpoint and drop the preset the link names.
export function pickLinkedVariant(recipe, requestedVariant, hwId, profiles, presetKey = null) {
  const linked = linkedVariant(recipe, requestedVariant, hwId, profiles);
  const preset = presetKey ? recipe.presets?.[presetKey] : null;
  if (requestedVariant || !preset?.variants?.length || preset.hardware !== hwId) return linked;
  if (!recipe.meta?.supported_variants?.[hwId] && preset.variants.includes(linked)) return linked;
  return presetVariantKey(recipe, preset, profiles?.[hwId], hwId) ?? linked;
}

function linkedVariant(recipe, requestedVariant, hwId, profiles) {
  const key = Object.hasOwn(recipe.variants || {}, requestedVariant) ? requestedVariant : "default";
  const profile = Object.hasOwn(profiles || {}, hwId) ? profiles[hwId] : null;
  if (requestedVariant || !profile
    || (profile.restricted && !(hwId in (recipe.meta?.hardware || {})))
    || !isHardwareSupported(recipe, hwId)) return key;
  if (recipe.meta?.supported_variants?.[hwId]) return pickFittingVariant(recipe, profile, hwId);

  // Respect the recipe author's per-hardware recommendation when provided.
  const preferred = hardwareKeyedValue(recipe.meta?.default_variant, profile, hwId);
  if (preferred && recipe.variants?.[preferred]
    && variantRunsOnHardware(profile, recipe.variants[preferred], hwId)) return preferred;

  const current = recipe.variants?.[key] || {};
  if (variantRunsOnHardware(profile, current, hwId)) return key;
  // When the default cannot run, prefer an exact hardware match.
  if (!current.supported_hardware?.includes(hwId)) {
    const exact = Object.entries(recipe.variants || {}).find(([, candidate]) =>
      candidate.supported_hardware?.includes(hwId)
      && variantRunsOnHardware(profile, candidate, hwId));
    if (exact) return exact[0];
  }
  return pickFittingVariant(recipe, profile, hwId) || key;
}

/**
 * Which variant a preset renders under when it doesn't name one itself.
 * `presets.<key>.variants` is empty for most presets: the author qualified the
 * numbers on this hardware, not on a checkpoint, so the builder resolves the
 * variant the same way opening that hardware without `?variant=` does.
 *
 * Returns null if no checkpoint can be selected. On listed hardware, a
 * preset's own list is intersected with the recipe's supported variants.
 */
export function presetVariantKey(recipe, p, hwProfile, hwId) {
  if (recipe.meta?.supported_variants?.[hwId]) {
    if (!p?.variants?.length) return pickFittingVariant(recipe, hwProfile, hwId);
    return p.variants.find((key) => !variantUnavailableReason(recipe, key, hwId, hwProfile)) ?? null;
  }
  if (p?.variants?.length) return p.variants[0];
  // The variant that hardware link opens on (`meta.default_variant` first),
  // so the published preset file and `?hardware=&preset=` render alike.
  const linked = linkedVariant(recipe, null, hwId, { [hwId]: hwProfile });
  if (recipe?.variants?.[linked] && variantRunsOnHardware(hwProfile, recipe.variants[linked], hwId)) return linked;
  // The `defaultVariant &&` guard is load-bearing: `variantRunsOnHardware`
  // answers `true` for an absent variant on scalable hardware (nothing about
  // it can be violated), which would select "default", miss in
  // `recipe.variants`, and silently drop the preset instead of falling
  // through to one that does run there. The schema requires
  // `variants.default`, so no current recipe reaches this — but the fallback
  // shouldn't rest on an invariant this function can't check.
  const defaultVariant = recipe?.variants?.default;
  if (defaultVariant && variantRunsOnHardware(hwProfile, defaultVariant, hwId)) return "default";
  return pickFittingVariant(recipe, hwProfile, hwId);
}

/**
 * Single-node PD splits the node 50/50 between prefill and decode. Each half
 * holds a full model across its TP group, so the node must fit 2× the model's
 * VRAM. Also requires at least 2 GPUs to split.
 */
export function pdFitsSingleNode(hwProfile, variant, hwProfileId = null) {
  if (!hwProfile || !variant) return false;
  const gpuCount = typeof hwProfile.gpu_count === "number" ? hwProfile.gpu_count : 0;
  if (gpuCount < 2) return false;
  const nodeVram = typeof hwProfile.vram_gb === "number" ? hwProfile.vram_gb : 0;
  const modelVram = variantVramMinimumGb(variant, hwProfileId);
  return nodeVram >= 2 * modelVram;
}

/**
 * Given a variant, pick the preferred default hardware:
 * - `meta.default_hardware` (the recipe author's editorial pick) when it
 *   resolves to a profile this variant can actually land on
 * - Else, if the variant requires Blackwell (e.g., NVFP4), prefer B200 then GB200
 * - Otherwise H200 is the canonical default
 * `recipe` is optional; when provided, hardware marked `unsupported` is excluded.
 *
 * `restricted` profiles (DGX Spark/Station, RTX Pro, TPU, Xeon) are candidates
 * only when the recipe declares them in `meta.hardware` — mirrors the picker
 * filter in CommandBuilder so the default is always a pill that renders.
 *
 * This is the landing hardware for both the builder (initial `useState`, before
 * the URL param and the stored global preference get their say) and the JSON
 * API's `recommended_command`. The API has neither of those signals, so
 * `default_hardware` is the only way an author can steer it.
 */
export function pickDefaultHardware(hwProfiles, variant, recipe, variantKey, allowVariantFallback = false) {
  const constraint = precisionHardwareConstraint(variant);
  const declared = recipe?.meta?.hardware || {};
  const compatible = Object.entries(hwProfiles).filter(
    ([id, p]) => (!p.restricted || id in declared)
      && (allowVariantFallback && recipe?.meta?.supported_variants?.[id]
        ? pickFittingVariant(recipe, p, id) != null
        : compatibleHardware(recipe, variantKey, variant, id, p))
  );

  // Author's pick wins over the generic heuristic below: it knows which GPU the
  // guide's numbers, the performance headline and the `verified` badge were
  // written against. Fail-open — an id that doesn't survive the filter above
  // (unknown to the taxonomy, wrong precision for this variant, opted out, or
  // an undeclared restricted profile) falls through silently.
  const authored = recipe?.meta?.default_hardware;
  if (authored && compatible.some(([id]) => id === authored)) return authored;

  if ([constraint?.generation].flat().includes("blackwell")) {
    if (compatible.some(([id]) => id === "b200")) return "b200";
    if (compatible.some(([id]) => id === "gb200")) return "gb200";
  }

  if (compatible.some(([id]) => id === "h200")) return "h200";
  // Fallback: NVIDIA-first, then alphabetical
  const brandOrder = { NVIDIA: 0, AMD: 1 };
  compatible.sort((a, b) => {
    const ba = brandOrder[a[1].brand] ?? 9;
    const bb = brandOrder[b[1].brand] ?? 9;
    if (ba !== bb) return ba - bb;
    return a[0].localeCompare(b[0]);
  });
  return compatible[0]?.[0] ?? (recipe?.meta?.supported_variants ? null : "h200");
}

// Shared URL initialization for the builder, dynamic API and static parent.
// Keep an explicit pair intact on a listed profile so the caller can report
// an invalid request before any of the legacy hardware fallbacks run.
export function pickLinkedSelection(recipe, requestedVariant, requestedHardware, profiles, presetPick) {
  const lists = recipe.meta?.supported_variants;
  const preset = recipe.presets?.[presetPick];
  const linkedHw = requestedHardware || (lists?.[preset?.hardware] ? preset.hardware : null);
  let variantKey = pickLinkedVariant(recipe, requestedVariant, linkedHw, profiles, presetPick);
  const variant = recipe.variants?.[variantKey] || {};
  const profile = Object.hasOwn(profiles, linkedHw) ? profiles[linkedHw] : null;
  const available = profile && (!profile.restricted || linkedHw in (recipe.meta?.hardware || {}));
  if ((profile && lists?.[linkedHw]) || (available && compatibleHardware(recipe, variantKey, variant, linkedHw, profile))) {
    return { hwId: linkedHw, variantKey };
  }
  const hwId = pickDefaultHardware(profiles, variant, recipe, variantKey, !requestedVariant);
  if (!requestedVariant && lists?.[hwId]) variantKey = pickLinkedVariant(recipe, null, hwId, profiles);
  return { hwId, variantKey };
}

// Resolve the Docker image / GPU flags / brand key for the active hardware.
// Shared by the install block (docker pull line) and the main command blocks
// (docker run wrapping). Precedence: exact variant+hardware override → the
// hardware profile's `docker_image` → variant.docker_image → model.docker_image
// → DEFAULT_IMAGE[brand]. A profile only sets one when nothing else runs on that
// hardware (Rubin's nightly), which is why it outranks a recipe's general pin.
//
// `docker_image` shapes:
//   "vllm/vllm-openai:x"                    (NVIDIA-only)
//   { nvidia, amd, tpu, intel }             (brand-keyed; each value is a string)
//   { cu129, cu130 }                        (NVIDIA CUDA-keyed — explicit paired tags,
//                                            auto-suffix is skipped in favor of these)
//   { nvidia: { cu129, cu130 }, amd, tpu }  (mixed: NVIDIA value may be a CUDA map)
// Exact variant+hardware overrides may also set
//   variants.<key>.hardware_overrides.<hw_id>.docker_image
//
const HCU_HOST_MOUNTS = [
  "/opt/hyhal:/opt/hyhal:ro",
  "/usr/local/hyhal:/usr/local/hyhal:ro",
];

function hcuDockerArgv() {
  return [
    "--device=/dev/kfd", "--device=/dev/dri", "--group-add", "video",
    "--cap-add=SYS_PTRACE",
    ...HCU_HOST_MOUNTS.flatMap((mount) => ["-v", mount]),
  ];
}

// vLLM's last CUDA 12.9 build is v0.32.0: from the 0.33.0 cycle on, release
// images, nightly images (`cu129-nightly` stopped updating) and the nightly
// wheel index (`/nightly/cu129`) are CUDA 13 (cu130) only.
export const LAST_CU129_RELEASE = "0.32.0";

export function versionBelow(v, floor) {
  const pa = String(v).split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(floor).split(".").map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] || 0) - (pb[i] || 0);
    if (d !== 0) return d < 0;
  }
  return false;
}

// Where the recipe header's "vLLM X.Y.Z+" badge points. A released floor links
// its GitHub release notes (when that release brought the model in). An
// unreleased floor (`nightly_required`) or a value that isn't a vLLM release
// number (a stray "nightly") has no notes page, so it links the docs' install-
// from-latest-code section instead. `nightly_required` is the "not released"
// signal: no network lookup at build time. null when the recipe states no
// floor at all (nothing to show).
const VLLM_RELEASE_RE = /^\d+\.\d+\.\d+(rc\d+)?$/;
const VLLM_NIGHTLY_DOCS =
  "https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html#install-the-latest-code";
export function vllmVersionLink(model = {}) {
  const v = String(model.min_vllm_version ?? "").trim();
  if (!v && model.nightly_required !== true) return null;
  if (model.nightly_required === true || !VLLM_RELEASE_RE.test(v)) {
    return { href: VLLM_NIGHTLY_DOCS, title: "Install vLLM from the latest code (nightly)", nightly: true };
  }
  return {
    href: `https://github.com/vllm-project/vllm/releases/tag/v${v}`,
    title: `vLLM ${v} release notes`,
    nightly: false,
  };
}

// Higher of two "X.Y.Z" version strings (missing/blank loses). Used to bump the
// displayed min vLLM version when the active variant needs a newer release than
// the recipe baseline (e.g. the DSpark checkpoint requires 0.25.0).
export function maxVersion(a, b) {
  if (!a) return b;
  if (!b) return a;
  const pa = String(a).split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(b).split(".").map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] || 0) - (pb[i] || 0);
    if (d !== 0) return d > 0 ? a : b;
  }
  return a;
}

// The CUDA 12.9 counterpart of an upstream `vllm/vllm-openai` tag, or null
// when none is published, so the Install block's cu129 toggle never
// synthesizes a tag that doesn't exist. `minVllmVersion` is the version the
// selected configuration needs: a model-specific tag (`gemma4-unified`) is
// cut from a tree of that age, so it has a `-cu129` sibling only below 0.33.0.
//   :latest       → :v0.32.0-cu129 (the last cu129 release; `latest-cu129`
//                   stops moving at 0.32.0), when the recipe runs on it
//   :vX.Y.Z       → :vX.Y.Z-cu129 for X.Y.Z < 0.33.0
//   nightly tags  → none
//   CUDA/OS-suffixed tags (`-cu130`, `-ubuntu2404`) → none
export function cu129DockerImage(image, minVllmVersion = null) {
  const m = /^vllm\/vllm-openai:(.+)$/.exec(image || "");
  if (!m) return null;
  const tag = m[1];
  const cutoff = "0.33.0";
  if (/nightly/.test(tag) || /(^|-)(cu\d|ubuntu)/.test(tag)) return null;
  const release = /^v(\d+\.\d+\.\d+)$/.exec(tag);
  if (release) return versionBelow(release[1], cutoff) ? `${image}-cu129` : null;
  if (minVllmVersion && !versionBelow(minVllmVersion, cutoff)) return null;
  if (tag === "latest") return `vllm/vllm-openai:v${LAST_CU129_RELEASE}-cu129`;
  return `${image}-cu129`;
}

// Install-path statement for this hardware (`{ pip: false, docker: { note } }`):
// the exact variant / recipe override block, else the hardware profile's, which
// covers hardware no wheel runs on regardless of the recipe.
export function hardwareInstall(recipe, variant, hwProfile, hwId) {
  return variant?.hardware_overrides?.[hwId]?.install
    || recipe?.hardware_overrides?.[hwId]?.install
    || hardwareOverrideEntries(variant?.hardware_overrides, hwProfile, hwId).general?.install
    || hwProfile?.install
    || null;
}

// A hardware install block's own pip command, `{ command, note? }`, e.g. a
// source build of the platform plugin that serves this recipe on that hardware.
export function hwPipOverride(hwInstall) {
  return hwInstall?.pip?.command ? hwInstall.pip : null;
}

function isDockerEnabled(recipe, variant, hwProfile) {
  return hwProfile?.brand !== "Apple" && resolveInstall(recipe, variant).docker !== false;
}

// vLLM's published image per brand: the release tags, or `:nightly` (all three
// brand repos publish one; NVIDIA's is CUDA 13 only, see `cu129DockerImage`).
export function defaultDockerImages(nightlyRequired = false) {
  return nightlyRequired
    ? {
        nvidia: "vllm/vllm-openai:nightly",
        amd: "vllm/vllm-openai-rocm:nightly",
        tpu: "vllm/vllm-tpu:nightly",
      }
    : {
        nvidia: "vllm/vllm-openai:latest",
        amd: "vllm/vllm-openai-rocm:latest",
        tpu: "vllm/vllm-tpu:latest",
        intel: "vllm/vllm-openai-cpu:latest-x86_64",
      };
}

// When a CUDA map is in play, `cudaMap` is returned so the caller can pick by
// the user's `dockerCudaVariant` toggle instead of appending `-cu129`.
export function computeDockerMeta(recipe, variant, hwProfile, hwId = null, taxonomy = null, pinnedImage = null) {
  // When `model.nightly_required: true` and no explicit `docker_image` pin,
  // swap the brand defaults to nightly tags so the Install block matches the
  // nightly pip wheel that's also being rendered. vLLM publishes `:nightly`
  // for all three brand repos; NVIDIA's is CUDA 13 only (see
  // `cu129DockerImage`).
  const nightlyRequired = recipe.model?.nightly_required === true;
  const DEFAULT_IMAGE = defaultDockerImages(nightlyRequired);
  const isAmd = hwProfile?.brand === "AMD";
  const isTpu = hwProfile?.generation === "tpu";
  const isXpu = hwProfile?.generation === "xpu";
  const isIntel = hwProfile?.generation === "cpu" || isXpu || hwProfile?.brand === "Intel";
  const isNpu = hwProfile?.generation === "npu";
  const isPpu = hwProfile?.generation === "ppu";
  const isHcu = hwProfile?.brand === "Hygon";
  const isApple = hwProfile?.brand === "Apple";
  // Ascend deliberately has no `brandKey` of its own: vLLM publishes no NPU
  // image, so every Ascend recipe pins one through `hardware_overrides`, which
  // the hardware image selection resolves before the brand defaults are consulted.
  const brandKey = isApple ? "apple" : isHcu ? "hygon" : isPpu ? "ppu" : isTpu ? "tpu" : isAmd ? "amd" : isIntel ? "intel" : "nvidia";
  // Exact variant+hardware image overrides win over variant-wide and
  // model-wide images (for example, an MI355X-only ROCm nightly).
  const { exact, general: generation } = hardwareOverrideEntries(variant?.hardware_overrides, hwProfile, hwId);
  const npu = {
    npuDeviceCount: isNpu ? hwProfile?.gpu_count ?? 1 : 0,
    ...(isNpu && ascendDockerOptions(hwId, exact)),
  };
  const imageOwner = [exact, generation, hwProfile].find((entry) => entry?.docker_image);

  const isCudaMap = (v) =>
    v && typeof v === "object" && ("cu129" in v || "cu130" in v);

  // Images whose entrypoint is not `vllm serve` (NVIDIA-base community builds
  // run nvidia_entrypoint.sh, which execs the first CMD token) need the serve
  // command restated in CMD, or the model id is executed as a path.
  const exactCmdPrefix = exact?.docker_serve_command ?? generation?.docker_serve_command;
  const cmdPrefix = typeof exactCmdPrefix === "string" && exactCmdPrefix.trim()
    ? exactCmdPrefix.trim()
    : null;
  const entrypoint = exact?.docker_entrypoint ?? generation?.docker_entrypoint ?? null;
  const dockerRun = { ...generation?.docker_run, ...exact?.docker_run };
  const shmSize = hwId
    ? variant?.hardware_overrides?.[hwId]?.docker_shm_size || null
    : null;

  let pinned = pinnedImage || imageOwner?.docker_image || null;
  let cudaMap = null;

  function applyOverride(override) {
    if (isPpu || isHcu || !override || pinned || cudaMap) return;
    if (typeof override === "string") {
      if (brandKey === "nvidia") pinned = override;
      return;
    }
    if (typeof override === "object") {
      const isBrandKeyed = "nvidia" in override || "amd" in override || "tpu" in override || "intel" in override;
      if (isBrandKeyed) {
        const brandValue = override[brandKey];
        if (typeof brandValue === "string") pinned = brandValue;
        else if (brandKey === "nvidia" && isCudaMap(brandValue)) cudaMap = brandValue;
      } else if (brandKey === "nvidia" && isCudaMap(override)) {
        cudaMap = override;
      }
    }
  }

  applyOverride(variant?.docker_image);
  // A partial variant override falls back to the model image for brands it
  // does not cover instead of skipping directly to the global default.
  applyOverride(recipe.model?.docker_image);

  const dockerEnabled = isDockerEnabled(recipe, variant, hwProfile)
    && hardwareInstall(recipe, variant, hwProfile, hwId)?.docker !== false
    && (!(isPpu || isHcu) || !!pinned);

  // Intel XPU ships in a dedicated image, not the CPU one. Otherwise, with a
  // CUDA map, `image` defaults to the cu130 (upstream baseline) pick so
  // toggle-unaware callers (the JSON API's renderings) still get a real tag;
  // the client's CUDA selector re-picks from `cudaMap` on top of this.
  const image = !dockerEnabled ? null : isXpu && !pinned
    ? "vllm/vllm-openai-xpu:latest"
    : pinned || (cudaMap ? cudaMap.cu130 || cudaMap.cu129 : null) || DEFAULT_IMAGE[brandKey];
  const gpuFlags = isApple || isPpu ? "" : isTpu
    ? "--privileged --network host \\\n  -v /dev/shm:/dev/shm"
    : isHcu
      ? hcuDockerArgv().join(" ")
    : isAmd
      ? "--device=/dev/kfd --device=/dev/dri \\\n  --security-opt seccomp=unconfined --group-add video"
    : isXpu
      ? "--device /dev/dri \\\n  -v /dev/dri/by-path:/dev/dri/by-path --shm-size=16g"
    : isNpu
      ? ascendDockerFlags(npu)
    : isIntel
      ? "--shm-size=16g"	
      : "--gpus all";
  return {
    image,
    cacheMount: taxonomy?.model_hubs?.[variant?.hub]?.cache,
    vllmVersion: image && image === imageOwner?.docker_image ? imageOwner.install?.docker?.vllm_version : undefined,
    dockerEnabled,
    gpuFlags,
    brandKey,
    isAmd,
    isTpu,
    isXpu,
    isIntel,
    isNpu,
    isPpu,
    isHcu,
    ...npu,
    pinned,
    cudaMap,
    nightlyRequired,
    cmdPrefix,
    entrypoint,
    dockerRun,
    shmSize,
    ipc: isNpu ? variant?.hardware_overrides?.[hwId]?.docker_ipc : undefined,
  };
}

// Apply PD mounts and memlock to workers and pool hosts even without an
// explicit device list. When assigned, keep each role on its physical NPUs.
export function dockerMetaForDevices(meta, devices) {
  if (!meta.isNpu) return meta;
  const worker = { ...meta, ascendPd: true, ...(devices && { npuDeviceIds: devices }) };
  return { ...worker, gpuFlags: ascendDockerFlags(worker) };
}

// Ascend PCP normally inherits the host's mask. A worker with assigned NPUs
// passes its own mask in the container environment instead.
function dockerWorkerFlags(meta, flags) {
  return meta.npuDeviceIds ? flags.filter((flag) => flag !== "--env=ASCEND_RT_VISIBLE_DEVICES") : flags;
}

// argv form of the brand-specific GPU flags from computeDockerMeta. Mirrors
// the shell-string above token-for-token so docker_command and docker_argv
// stay consistent.
function dockerGpuArgv(meta) {
  if (meta.isPpu || meta.brandKey === "apple") return [];
  if (meta.isHcu) return hcuDockerArgv();
  if (meta.isTpu) return ["--privileged", "--network", "host", "-v", "/dev/shm:/dev/shm"];
  if (meta.isAmd) {
    return [
      "--device=/dev/kfd", "--device=/dev/dri",
      "--security-opt", "seccomp=unconfined",
      "--group-add", "video",
    ];
  }
  if (meta.isXpu) {
    return ["--device", "/dev/dri", "-v", "/dev/dri/by-path:/dev/dri/by-path", "--shm-size", "16g"];
  }
  if (meta.isNpu) {
    return ascendDockerArgv(meta);
  }
  if (meta.isIntel) {
    return ["--shm-size", "16g"];
  }	
  return ["--gpus", "all"];
}

// Env vars pointing at host-written config files (Mooncake's *_CONFIG_PATH
// heredocs) need the file inside the container too — bind the host path to
// the same path so the `-e` value stays valid there. Read-only: the serve
// process only consumes the config.
function configPathMounts(env, quoteEnv = false) {
  return Object.entries(env || {})
    .filter(([k]) => k.endsWith("_CONFIG_PATH"))
    .map(([, v]) => {
      const path = quoteEnv ? shellEnvValue(v) : v;
      return `${path}:${path}:ro`;
    });
}

// A recipe may serve a checkpoint from disk instead of an HF id — either because
// the repo is gated and must be fetched with `hf download` first, or because one
// repo ships several independently served partitions (MiniMax H3's FL2VA /
// Ref2VA). The HF cache mount can't reach those, so bind the served directory at
// the SAME absolute path inside the container: the rendered `vllm serve <path>`
// then resolves identically in and out of Docker. Read-only — weights are never
// written to. Returns [] for HF ids, which need no mount.
function localModelMount(modelId) {
  return typeof modelId === "string" && modelId.startsWith("/")
    ? [`${modelId}:${modelId}:ro`]
    : [];
}

// The value a command actually runs with for an integer flag: the last
// occurrence wins, as in dedupeArgs.
export function lastIntFlag(tokens, flag, fallback) {
  for (let i = tokens.length - 1; i >= 0; i--) {
    const t = tokens[i];
    if (typeof t !== "string") continue;
    const raw = t === flag ? tokens[i + 1] : t.startsWith(`${flag}=`) ? t.slice(flag.length + 1) : null;
    if (raw == null) continue;
    const v = Number(raw);
    if (Number.isInteger(v) && v > 0) return v;
  }
  return fallback;
}

// Port to publish, read off the command's own `--port` so a strategy that
// serves behind a router (on 8100) stays reachable from the host.
function servedPort(tokens, fallback = 8000) {
  return lastIntFlag(tokens, "--port", fallback);
}

// Wrap a `vllm serve MODEL <args>` command in `docker run`. The vllm/vllm-openai
// image's entrypoint is `vllm serve`, so we pass MODEL and the trailing args as
// CMD. `cmdPrefix` (e.g. "vllm serve") is restated before MODEL for images whose
// entrypoint is something else. Env vars become `-e KEY=VAL` inside the container.
// `extraFlags` are runtime flags a component needs on top of the GPU ones
// (a PD KV connector's RDMA device and locked-memory limit).
export function buildDockerRun(options) {
  const { command, env, image, gpuFlags, port = null, isNpu = false, isPpu = false, isHcu = false, cmdPrefix = null, entrypoint = null, setupCommand = null, hostNetwork = false, shmSize = "16g", cacheMount = "~/.cache/huggingface:/root/.cache/huggingface" } = options;
  const extraFlags = dockerWorkerFlags(options, options.extraFlags || []);
  const envFlags = Object.entries(env || {})
    .map(([key, value]) => `-e ${shellEnvAssignment(key, value, options.quoteEnv)}`)
    .join(" \\\n  ");
  const dockerRun = options.dockerRun || {};
  const modelId = command.match(/^vllm serve (\S+)/)?.[1] || "MODEL";
  const localMount = localModelMount(modelId);
  const files = [...localMount, ...configPathMounts(env, options.quoteEnv)];
  const mountFlags = (isNpu ? ascendWorkerMounts(options, cacheMount, files) : files)
    .map((m) => `-v ${m}`)
    .join(" \\\n  ");
  // A missing host path makes the bind mount silently yield an empty directory,
  // so state the prerequisite right above the command that depends on it. This
  // stays a bare reminder on purpose: the runnable fetch step belongs in the
  // recipe's `dependencies` (with `install_modes: [pip, docker]` so the Docker
  // tab shows it too), where it is copy-pastable rather than commented out.
  // Restating it here would mean guessing which dependency is the download.
  const prereq = localMount.length
    ? `# ${modelId} must already exist on the host — bind-mounted read-only below.\n`
    : "";
  const serveBody = command.replace(/^vllm serve \S+\s*\\?\n?\s*/, "");
  // Ascend uses host networking and an explicit shm size; `-p` is a no-op
  // under `--net=host` and hid the required `--shm-size` on 950PR.
  const pubPort = port ?? servedPort(serveBody.split(/\s+/));
  const runtimeFlags = isHcu
    ? "--network host --ipc host --privileged --init --ulimit stack=-1:-1 --ulimit memlock=-1:-1 --security-opt seccomp=unconfined"
    : isPpu
    ? "--network host --ipc host --privileged --init --ulimit memlock=-1:-1 --security-opt seccomp=unconfined"
    : isNpu
    ? `--net=host ${options.ipc === "host" ? "--ipc=host" : `--shm-size=${shmSize || "16g"}`}`
    : `--privileged --ipc=host ${hostNetwork ? "--network host" : `-p ${pubPort}:${pubPort}`}`;
  const gpuPrefix = gpuFlags ? ` ${gpuFlags} \\\n  ` : " ";
  const containerFlags = dockerRun.detach ? " -d" : "";
  const base = `${prereq}docker run${containerFlags}${gpuPrefix}${runtimeFlags} \\${extraFlags.length ? `\n  ${extraFlags.join(" ")} \\` : ""}
  -v ${cacheMount} \\${mountFlags ? `\n  ${mountFlags} \\` : ""}${envFlags ? `\n  ${envFlags} \\` : ""}`;
  const setup = setupCommand
    ? `--entrypoint /bin/sh ${image} -c ${shellQuote(`${setupCommand} && exec vllm serve "$@"`)} vllm-grpc ${modelId}`
    : null;
  const imageHead = `${entrypoint ? `--entrypoint ${shellQuote(entrypoint)} ` : ""}${image}`;
  const cmdHead = setup || (cmdPrefix ? `${imageHead} \\\n  ${cmdPrefix} ${modelId}` : `${imageHead} ${modelId}`);
  return `${base}
  ${cmdHead}${serveBody ? ` \\\n  ${serveBody}` : ""}`;
}

// argv companion to buildDockerRun. `argv` here is the inner command's argv —
// `["vllm", "serve", "<model>", ...flags]` from formatArgv. Returns the full
// docker-run argv ready to spawn without a shell.
export function buildDockerArgv({ argv, env, meta, port = null, hostNetwork = false, extraFlags = [] }) {
  const pubPort = port ?? servedPort(argv);
  const envFlags = [];
  for (const [k, v] of Object.entries(env || {})) {
    envFlags.push("-e", isEnvPassthrough(k, v) ? k : `${k}=${v}`);
  }
  // `vllm serve <model> <...flags>` → CMD becomes `<model> <...flags>` since
  // the image's entrypoint is already `vllm serve`.
  const cmdArgs = argv[0] === "vllm" && argv[1] === "serve" ? argv.slice(2) : argv;
  const dockerRun = meta.dockerRun || {};
  const mountFlags = [];
  const cacheMount = meta.cacheMount || "~/.cache/huggingface:/root/.cache/huggingface";
  const files = [...localModelMount(cmdArgs[0]), ...configPathMounts(env)];
  for (const m of meta.isNpu ? ascendWorkerMounts(meta, cacheMount, files) : files) {
    mountFlags.push("-v", m);
  }
  const runtimeFlags = meta.isHcu
    ? ["--network", "host", "--ipc", "host", "--privileged", "--init", "--ulimit", "stack=-1:-1", "--ulimit", "memlock=-1:-1", "--security-opt", "seccomp=unconfined"]
    : meta.isPpu
    ? ["--network", "host", "--ipc", "host", "--privileged", "--init", "--ulimit", "memlock=-1:-1", "--security-opt", "seccomp=unconfined"]
    : meta.isNpu
    ? ["--net=host", ...(meta.ipc === "host" ? ["--ipc=host"] : ["--shm-size", meta.shmSize || "16g"])]
    : ["--privileged", "--ipc=host", ...(hostNetwork ? ["--network", "host"] : ["-p", `${pubPort}:${pubPort}`])];
  const base = [
    "docker", "run",
    ...(dockerRun.detach ? ["-d"] : []),
    ...dockerGpuArgv(meta),
    ...runtimeFlags,
    ...dockerWorkerFlags(meta, extraFlags),
    "-v", cacheMount,
    ...mountFlags,
    ...envFlags,
    ...(meta.entrypoint ? ["--entrypoint", meta.entrypoint] : []),
  ];
  return [
    ...base,
    meta.image,
    ...(meta.cmdPrefix ? meta.cmdPrefix.split(/\s+/) : []),
    ...cmdArgs,
  ];
}

// Dedupe `--flag value` pairs by keeping only the LAST occurrence of each
// flag. Matches shell "last wins" semantics and makes recipe/variant/
// hardware overrides transparently shadow strategy defaults — the strategy
// YAML sets a baseline, anything the recipe author writes later overrides
// it without leaving stale pairs in the rendered command.
function dedupeArgs(args) {
  // Parse into units so (flag, value) stay together.
  const units = [];
  for (let i = 0; i < args.length; i++) {
    const cur = args[i];
    if (typeof cur === "string" && cur.startsWith("-")) {
      const next = args[i + 1];
      if (next !== undefined && !(typeof next === "string" && next.startsWith("-"))) {
        units.push({ flag: cur, value: next });
        i++;
      } else {
        units.push({ flag: cur });
      }
    } else {
      units.push({ positional: cur });
    }
  }
  // Last-wins: walk backward, mark first sighting of each flag as keep.
  const seen = new Set();
  const keep = new Array(units.length).fill(false);
  for (let i = units.length - 1; i >= 0; i--) {
    const u = units[i];
    if (u.positional !== undefined) {
      keep[i] = true;
    } else if (!seen.has(u.flag)) {
      seen.add(u.flag);
      keep[i] = true;
    }
  }
  const out = [];
  for (let i = 0; i < units.length; i++) {
    if (!keep[i]) continue;
    const u = units[i];
    if (u.positional !== undefined) out.push(u.positional);
    else {
      out.push(u.flag);
      if (u.value !== undefined) out.push(u.value);
    }
  }
  return out;
}

// Drop every occurrence of `flags` (and any value following one) from an arg
// list. Backs a strategy's `remove_args`, the only way to unset a boolean flag
// a recipe declares globally: dedupeArgs is last-wins, so it can override a
// value but never remove a bare switch.
function stripArgs(args, flags) {
  const drop = new Set(flags);
  const out = [];
  for (let i = 0; i < args.length; i++) {
    if (!drop.has(args[i])) {
      out.push(args[i]);
      continue;
    }
    const next = args[i + 1];
    if (next !== undefined && !(typeof next === "string" && next.startsWith("-"))) i++;
  }
  return out;
}

// Dynamo's worker launcher accepts vLLM engine arguments, but chat parser
// options live in Dynamo's own CLI. Keep the engine reasoning parser too.
function dynamoParserArgs(args, config, warnings) {
  const explicit = {
    tool_calling: args.includes("--dyn-tool-call-parser"),
    reasoning: args.includes("--dyn-reasoning-parser"),
  };
  const out = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "--enable-auto-tool-choice") continue;
    if (arg === "--tool-call-parser" || arg === "--reasoning-parser") {
      const parser = args[i + 1];
      if (parser === undefined || (typeof parser === "string" && parser.startsWith("-"))) continue;
      const kind = arg === "--tool-call-parser" ? "tool_calling" : "reasoning";
      // vLLM still needs its engine-side reasoning parser, with its own name.
      if (kind === "reasoning") out.push(arg, parser);
      if (!explicit[kind]) {
        const names = config.parser_map?.[kind] || {};
        if (Object.hasOwn(names, parser)) {
          out.push(kind === "tool_calling" ? "--dyn-tool-call-parser" : "--dyn-reasoning-parser", names[parser]);
        } else {
          warnings.add(`Dynamo ${config.version} has no mapped ${kind === "tool_calling" ? "tool-call" : "reasoning"} parser for "${parser}". The corresponding --dyn-* flag is omitted; that feature is unavailable through the frontend.`);
        }
      }
      i++;
      continue;
    }
    out.push(arg);
  }
  return out;
}

/**
 * Resolve the `vllm serve --omni` command for a vllm-omni recipe.
 *
 * Much simpler than the regular `resolveCommand`: no strategy logic, no
 * multi-node, no router. Just a single online-serving process whose model id
 * (and optionally extra args) can be swapped per omni task — e.g. Wan2.2 picks
 * a different checkpoint for T2V vs I2V vs TI2V.
 *
 * `task` is the resolved entry from `resolveOmniTasks(recipe)`:
 *   { id, modelId?, extraArgs?, ... }
 *
 * Outliers:
 *   - `recipe.omni.serve_binary: "vllm-omni serve"` swaps the binary. Currently
 *     unused, and new recipes should not set it. It exists only for recipes
 *     pinned below vLLM 0.20.0, which is where the `vllm` console-script grew
 *     the `--omni` delegation into vllm-omni's entrypoint; on 0.20.0+ both
 *     binaries reach the same handler, so the default `vllm serve` is correct.
 *   - `recipe.omni.port` overrides the rendered `--port` flag (default 8000).
 */
export function resolveOmniCommand(recipe, variantKey, task, hwProfile, hwProfileId = null) {
  checkVariant(recipe, variantKey, hwProfileId, hwProfile);
  const variant = recipe.variants?.[variantKey] || recipe.variants?.default || {};
  const modelId = task?.modelId || variant.model_id || recipe.model?.model_id || "unknown";
  const env = {};
  Object.assign(env, recipe.model?.base_env || {});
  if (variantKey !== "default" && variant.extra_env) Object.assign(env, variant.extra_env);
  removeEnvKeys(env, variant.remove_env);
  const { general: ho, exact: recipeExactHo } = hardwareOverrideEntries(recipe.hardware_overrides, hwProfile, hwProfileId);
  if (ho?.extra_env) Object.assign(env, ho.extra_env);
  const { general: variantGenHo, exact: variantExactHo } = hardwareOverrideEntries(variant?.hardware_overrides, hwProfile, hwProfileId);
  if (variantGenHo?.extra_env) Object.assign(env, variantGenHo.extra_env);
  applyEnvLayer(env, recipeExactHo, "extra_env");
  applyEnvLayer(env, variantExactHo, "extra_env");

  const args = [];
  args.push(...(variant.base_args ?? recipe.model?.base_args ?? []));
  if (variantKey !== "default" && variant.extra_args) args.push(...variant.extra_args);
  if (task?.extraArgs?.length) args.push(...task.extraArgs);
  if (ho?.extra_args) args.push(...ho.extra_args);
  if (variantGenHo?.extra_args) args.push(...variantGenHo.extra_args);
  if (recipeExactHo?.extra_args) args.push(...recipeExactHo.extra_args);
  if (variantExactHo?.extra_args) args.push(...variantExactHo.extra_args);
  // `omni.port` is the recipe's port override. Emit it after the arg sources
  // above so dedupeArgs's last-wins rule lets it beat a `--port` already
  // declared in base_args. Left unset, the served port is vllm's own default
  // (8000), which is what the client-side curl renderer assumes.
  if (recipe.omni?.port) args.push("--port", String(recipe.omni.port));
  // --omni is the toggle that puts vllm into omni-handler mode. Always emit it
  // last — dedupeArgs's last-wins rule keeps it idempotent if the recipe also
  // declares it in base_args.
  args.push("--omni");

  const serveBinary = recipe.omni?.serve_binary || "vllm serve";

  const filtered = dedupeArgs(args.filter(Boolean));
  const lines = [];
  for (let i = 0; i < filtered.length; i++) {
    const cur = filtered[i];
    const next = filtered[i + 1];
    if (cur.startsWith("-") && next !== undefined && !next.startsWith("-")) {
      lines.push(`${cur} ${shellQuote(next)}`);
      i++;
    } else {
      lines.push(cur);
    }
  }
  const command = lines.length === 0
    ? `${serveBinary} ${modelId}`
    : `${serveBinary} ${modelId} \\\n  ${lines.join(" \\\n  ")}`;

  return { command, env, modelId, argv: [...serveBinary.split(/\s+/), modelId, ...filtered] };
}

/**
 * Whether the pd_cluster `dynamo` block can run on this hardware — gated by
 * its optional `brands` allowlist (absent = any brand). Shared by the builder
 * (pill disabled) and synthesis (falls back to the native router).
 */
export function isDynamoSupportedOnHardware(dynamoCfg, hwProfile) {
  if (!dynamoCfg) return false;
  const brands = dynamoCfg.brands;
  return !Array.isArray(brands) || brands.includes(hwProfile?.brand);
}

/**
 * Normalize the `dynamo.install` field to a list of `{ command, note?,
 * optional? }` steps — accepts a bare string for brevity.
 */
export function dynamoInstallSteps(dynamoCfg) {
  const raw = dynamoCfg?.install;
  if (!raw) return [];
  const list = Array.isArray(raw) ? raw : [raw];
  return list.map((x) => (typeof x === "string" ? { command: x } : x)).filter((x) => x?.command);
}

// The first SMG recipe path uses connector-aware HTTP registration. DEP rank
// routing and composed KV connectors need separate validation before opting in.
export function smgUnsupportedReason(recipe, strategy, pdNodes, kvOffload, transport = "http", hwProfile = null, hwProfileId = null) {
  if (!strategy?.smg) return "SMG is not configured for this strategy.";
  if (transport === "grpc" && (!recipe.model?.smg_grpc || !strategy.smg.grpc)) {
    return "SMG gRPC is only enabled for Kimi K3, MiniMax M3, GLM-5.3 and DeepSeek-V4.1-Flash.";
  }
  if (kvOffload) return "SMG currently supports NIXL without KV offload. Disable KV offload to use SMG.";
  const allowed = pdPoolModes(recipe);
  for (const role of ["prefill", "decode"]) {
    const requested = pdNodes?.[role]?.parallelism
      || pdRoleParallelism(recipe, strategy, role, hwProfile, hwProfileId);
    const mode = allowed.includes(requested) ? requested : allowed[0];
    if (mode === "dep") return "SMG DEP rank routing is not enabled in this recipe. Use TP or TEP for both pools.";
  }
  return null;
}

/**
 * Resolve a complete vllm serve command from recipe + user selections.
 *
 * Returns: { command, env, deployType } for single_node/multi_node,
 *          { prefillCommand, decodeCommand, routerConfig, env, deployType } for pd_cluster.
 */
/**
 * Decode context parallelism (DCP). A recipe opts in with
 * `decode_context_parallel.sizes` — a list, or a hardware-keyed map of lists
 * (exact GPU id > generation > brand > `default`) — naming the DCP sizes that
 * were qualified on that hardware. Returns the sorted sizes above 1.
 */
export function dcpSizesFor(recipe, hwProfile, hwProfileId) {
  const raw = recipe?.decode_context_parallel?.sizes;
  const list = Array.isArray(raw) ? raw : hardwareKeyedValue(raw, hwProfile, hwProfileId);
  if (!Array.isArray(list)) return [];
  return [...new Set(list.filter((n) => Number.isInteger(n) && n > 1))].sort((a, b) => a - b);
}

function lastFlagValue(args, flag) {
  const i = args.lastIndexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
}

/**
 * Set (size > 0) or drop (size 0) `--decode-context-parallel-size` in an argv.
 * An existing flag is rewritten in place so the argument order is stable; when
 * it is absent the flag is appended with the recipe's `comm_backend`. Dropping
 * also removes `--dcp-comm-backend`, which is meaningless without DCP.
 */
function applyDcpSize(args, size, commBackend) {
  const SIZE = "--decode-context-parallel-size";
  const BACKEND = "--dcp-comm-backend";
  if (size === 0) return stripArgs(args, [SIZE, BACKEND]);
  if (!args.includes(SIZE)) {
    return [...args, SIZE, String(size), ...(commBackend && !args.includes(BACKEND) ? [BACKEND, commBackend] : [])];
  }
  return args.map((a, i) => (args[i - 1] === SIZE ? String(size) : a));
}

// The last two parameters are the user's tuned-preset pick and point pick (see
// recipe-presets.js): an undefined preset follows the recipe's default for
// this hardware + strategy + variant, "baseline" opts out, a key selects that
// preset; an undefined point follows the preset's default point.
//
// `result.preset` = { selected, options, point: { selected, options } | null,
// select, image } — `select` is the builder state the preset implies, which
// the CALLER applies (the builder to its pills, the JSON API to the params it
// passes): synthesis renders whatever frontend / router / features it is given.
export function resolveCommand(...params) {
  const dcpOut = {};
  const [recipe, variantKey, strategyName, hwProfileId, , strategies, taxonomy] = params;
  checkVariant(recipe, variantKey, hwProfileId, taxonomy?.hardware_profiles?.[hwProfileId]);
  const pick = resolvePresetKey(recipe, hwProfileId, strategyName, params[17], variantKey);
  const candidate = recipe?.presets?.[pick];
  const backend = candidate?.select?.kv_offload;
  const presetKey = (candidate?.pd_launch || candidate?.single_engine_pool) && (params[11] !== backend || recipe.kv_offload_support?.[backend] === "unsupported")
    ? BASELINE : pick;
  const raw = recipe?.presets?.[presetKey];
  const hwProfile = taxonomy?.hardware_profiles?.[hwProfileId];
  const inheritedRoleMode = (role) => pdRoleParallelism(recipe, strategies?.[strategyName], role,
    hwProfile, hwProfileId);
  const inheritsStrategyTp = (role, mode, nodes) => {
    const presetRole = raw?.roles?.[role];
    const strategyNodes = pdRoleNodes(recipe, role, hwProfile, hwProfileId);
    // A point that drops a preset's TP or changes mode starts a fresh layout.
    return presetRole?.tp == null && (presetRole?.parallelism ?? mode) === mode
      && inheritedRoleMode(role) === mode && (strategyNodes == null || strategyNodes === nodes);
  };
  const eff = raw ? effectivePreset(raw, params[18], inheritedRoleMode, hwProfile?.gpu_count) : null;
  if ((raw?.pd_launch || raw?.single_engine_pool) && eff.select?.kv_offload !== backend) {
    const layout = raw.pd_launch ? "pd_launch" : "single_engine_pool";
    throw new RangeError(`${layout}: a pool point must keep its preset backend`);
  }
  params[0] = withPreset(recipe, presetKey, hwProfileId, strategyName, { variantKey, effectivePreset: eff });
  const result = resolveCommandImpl(dcpOut, ...params.slice(0, 17), params[19] ?? null, eff, inheritsStrategyTp, params[20]);
  if (result && typeof result === "object" && !Array.isArray(result)) {
    if (result.deployType === "pd_cluster" && result.router && eff?.router_port !== undefined) {
      result.router.port = eff.router_port;
    }
    result.dcp = dcpOut.get?.() ?? null;
    // A companion override whose companion isn't running here (the reader
    // switched its KV Offload option off, or the preset's `select` never turns
    // it on) is skipped like a json_args edit to an absent connector: the
    // builder renders on, strict preset renderings fail the build.
    const running = new Set((result.companions || []).map((c) => c.feature));
    const idle = Object.keys(eff?.companion_overrides || {}).filter((id) => !running.has(id));
    if (idle.length) {
      result.presetWarnings = [...(result.presetWarnings || []),
        ...idle.map((id) => `companion_overrides: ${id} has no companion running in this configuration`)];
    }
    const options = matchingPresets(recipe, hwProfileId, strategyName, variantKey);
    const points = raw ? presetPoints(raw) : [];
    result.preset = options.length
      ? {
        selected: presetKey,
        options,
        point: points.length ? { selected: eff?.point ?? null, options: points } : null,
        select: eff?.select || null,
        image: presetImage(eff?.image),
      }
      : null;
  }
  return result;
}

// `dcpSize` is the user's Decode Context Parallelism pick: null follows the
// recipe's own default, 1 forces DCP off, N > 1 selects that size.
function resolveCommandImpl(dcpOut, recipe, variantKey, strategyName, hwProfileId, enabledFeatures, strategies, taxonomy, advancedArgs = [], nodeCount = 1, pdNodes = null, featureModes = {}, kvOffload = null, kvInstances = null, frontend = undefined, pdRouter = null, pdTransport = "http", dcpSize = null, pdConnectorPick = null, preset = null, inheritsStrategyTp, poolInputs) {
  const presetSelect = preset?.select;
  const variant = recipe.variants?.[variantKey] || recipe.variants?.default || {};
  enabledFeatures = (enabledFeatures || []).filter((key) => isFeatureAllowedForVariant(variant, key));
  const strategy = strategies[strategyName] || {};
  const internalMultiNodeDp = nodeCount > 1 && preset?.strategy === strategyName
    && preset.data_parallel_lb === "internal" && ["multi_node_dep", "multi_node_tp_dp"].includes(strategyName);
  const hwProfile = taxonomy.hardware_profiles?.[hwProfileId] || {};
  const poolLaunch = preset?.pd_launch && kvOffload === presetSelect?.kv_offload;
  if (poolLaunch) validatePoolPreset(preset, hwProfile, recipe.model?.architecture);
  const singlePool = preset?.single_engine_pool && kvOffload === presetSelect?.kv_offload;
  if (singlePool) {
    validateSingleEnginePool(preset, hwProfile);
    frontend = "python";
  }
  const gen = normalizeGeneration(hwProfile.generation || hwProfile.gpu_generation);
  const gpuCount = typeof hwProfile.gpu_count === "number" ? hwProfile.gpu_count : 1;
  const sharedNode = strategy.deploy_type === "pd_cluster" && preset?.shared_node === true;
  const instanceTransfer = pdInstanceTransfer(preset?.roles);
  const hasPdInstances = !!instanceTransfer;
  if (sharedNode && hasPdInstances) throw new RangeError("PD shared_node cannot declare instances. Independent instances require dedicated nodes.");
  const hasDeviceList = strategy.deploy_type === "pd_cluster"
    && ["prefill", "decode"].some((role) => preset?.roles?.[role]?.devices !== undefined);
  if (sharedNode && hasDeviceList) throw new RangeError("PD shared_node assigns both device lists; omit roles.<role>.devices.");
  if ((sharedNode || hasDeviceList) && !["Huawei", "NVIDIA", "AMD"].includes(hwProfile.brand)) {
    throw new RangeError(`PD ${sharedNode ? "shared_node" : "devices"} requires hardware with a supported per-process device mask.`);
  }
  if (sharedNode) {
    if (!Number.isInteger(gpuCount) || gpuCount < 2 || gpuCount % 2 !== 0) {
      throw new RangeError("PD shared_node requires an even number of at least two devices on one host.");
    }
    const minDevices = minGpusForStrategy(recipe, strategyName, hwProfileId);
    if (minDevices > gpuCount) {
      throw new RangeError(`PD shared_node has ${gpuCount} devices on one host, but pd_cluster requires ${minDevices}.`);
    }
    nodeCount = 1;
  }
  const roleHost = (role, meta, node = 0) => sharedNode ? "$PD_WORKER_HOST" : pdNodeHost(role, meta, node);
  // Recipe args, connector JSON and environment values can embed the role host.
  const sharedHost = (value) => typeof value === "string"
    ? value.replace(/\$(?:PREFILL|DECODE)_NODE_\d+\b|\$\{(?:PREFILL|DECODE)_NODE_\d+\}/g, "$PD_WORKER_HOST") : value;
  const totalGpus = gpuCount * Math.max(1, nodeCount);
  const standaloneNodes = strategy.deploy_type === "multi_node" ? nodeCount : 1;
  const standaloneWidth = (axis) => preset?.[axis]
    ?? parallelSizeForHardware(recipe.strategy_overrides?.[strategyName]?.[axis], hwProfile, hwProfileId);
  if (preset?.dp !== undefined && !supportsInstanceTopology(strategyName)) {
    throw new RangeError(`Instance topology: ${strategyName} does not support a standalone parallel layout.`);
  }
  const instanceTopology = preset?.dp !== undefined
    ? resolveInstanceTopology({ dp: preset.dp, pp: standaloneWidth("pp"), pcp: standaloneWidth("pcp"),
      tp: standaloneWidth("tp"), nodes: standaloneNodes, devicesPerNode: gpuCount, architecture: recipe.model?.architecture }) : null;
  const nativePcpDeclaration = instanceTopology?.pcp ?? nativeParallelSize(recipe, strategyName, "pcp", hwProfile, hwProfileId);
  const nativePcp = nativePcpDeclaration ?? 1;
  if (instanceTopology && strategy.deploy_type === "multi_node" && nodeCount < 2) {
    throw new RangeError("Instance topology: a multi-node strategy requires at least two nodes.");
  }
  if (!instanceTopology && strategyName === "multi_node_tp" && nativePcp > 1 && nodeCount < 2) {
    throw new RangeError("PCP on multi_node_tp requires at least two nodes.");
  }
  const strategyTp = nativeParallelSize(recipe, strategyName, "tp", hwProfile, hwProfileId);
  const nativeTopology = (args) => instanceTopology ? { instanceTopology, tp: instanceTopology.tp, pcp: instanceTopology.pcp } : nativePcp > 1
    ? { pcp: nativePcp, tp: Number(lastFlagValue(args, "--tensor-parallel-size")) || 1 } : {};

  // single_node_tp TP size precedence (see resolveSingleNodeTp):
  //   1. `variant.tp` (number or hardware-aware map)
  //   2. `strategy_overrides.single_node_tp.tp` (recipe-wide override)
  //   3. auto-fit from `variant.vram_minimum_gb` / per-GPU VRAM.
  //   4. gpuCount (legacy fan-out when the recipe has no VRAM hint).
  //
  // TEP/DEP require full TP by topology; multi-node is explicit scale-out.
  const singleNodeTp = resolveSingleNodeTp(
    recipe,
    variant,
    hwProfile,
    strategyName,
    hwProfileId,
  );

  // The served checkpoint is owned by the variant axis (variant.model_id > base).
  // Spec-decoding modes are single-select and contribute only args (the
  // --speculative-config), so exactly one is ever emitted. A fused-spec
  // checkpoint (e.g. DeepSeek-V4-Pro-DSpark) is a variant that steers the spec
  // mode via `default_modes`; the mode never overrides model_id.
  const modelId = variant.model_id || recipe.model?.model_id || "unknown";
  const variantHardwareOverride = variant?.hardware_overrides?.[hwProfileId];

  // Mooncake composition: `kvOffload` may name a kv_store deployment
  // (deploy_type: kv_store_lb). It does NOT replace the serving strategy —
  // the KV layer is orthogonal to parallelism — instead the serving strategy
  // builds each instance's command as usual, the kv store's connector args +
  // env are appended (last-wins), and the result is wrapped in the
  // router/master/(store) deployment shell. Under pd_cluster the per-role
  // MultiConnector path composes instead (see buildArgs step 8).
  const kvStoreStrat = kvOffload && strategies?.[kvOffload]?.deploy_type === "kv_store_lb"
    ? strategies[kvOffload]
    : null;
  const kvComposing = !!kvStoreStrat && strategy.deploy_type !== "pd_cluster";

  // PD orchestrator: "dynamo" swaps vllm-router for the strategy YAML's
  // `dynamo` block — same pools/parallelism, but each role launches through
  // `python3 -m dynamo.vllm --disaggregation-mode <role>` and dynamo.frontend
  // fronts them. Any other value (or a strategy without the block) = native.
  const hub = taxonomy.model_hubs?.[variant.hub];
  const fixedTransfer = fixedAscendTransfer(preset, hwProfile, pdRouter);
  if (fixedTransfer) {
    pdRouter = fixedTransfer.router;
    pdConnectorPick = fixedTransfer.connector;
  }
  const hubRouterReason = hub?.unsupported_routers?.[pdRouter];
  const dynamo = strategy.deploy_type === "pd_cluster" && pdRouter === "dynamo"
      && !hubRouterReason && isDynamoSupportedOnHardware(strategy.dynamo, hwProfile)
    ? strategy.dynamo
    : null;
  const parserWarnings = new Set();
  const presetWarnings = new Set();
  let routerUnavailableReason = strategy.deploy_type === "pd_cluster"
    ? hubRouterReason || (pdRouter === "smg"
      ? smgUnsupportedReason(recipe, strategy, pdNodes, kvOffload, pdTransport, hwProfile, hwProfileId) : null)
    : null;
  let smg = strategy.deploy_type === "pd_cluster" && pdRouter === "smg" && !routerUnavailableReason
    ? strategy.smg : null;

  let smgGrpc = !!smg && pdTransport === "grpc";
  const ascendReason = hub?.unsupported_routers?.ascend || ascendPdUnavailableReason(strategy, hwProfile, presetSelect, "pd_router");
  const motorReason = hubRouterReason || ascendReason || (fixedTransfer?.router !== "motor"
    || !isDynamoSupportedOnHardware(strategy.motor, hwProfile)
    ? "MindIE Motor Coordinator requires a Huawei PD preset that enables Motor with Mooncake (Ascend)." : null);
  const motor = pdRouter === "motor" && !motorReason ? strategy.motor : null;
  // The worker launch contract (including PCP, explicit DP and instance
  // layouts) stays Ascend under both HTTP routers.
  const ascend = motor || (pdRouter === "ascend" && !ascendReason) ? strategy.ascend : null;
  const routerKey = dynamo ? "dynamo" : smg ? "smg" : ascend ? "ascend" : "vllm";
  const externalDp = strategy[routerKey]?.data_parallel_lb === "external";
  const prefillPcp = pdRoleValue(recipe, "prefill", "pcp", hwProfile, hwProfileId)
    ?? parallelSizeForHardware(strategy.prefill?.pcp, hwProfile, hwProfileId) ?? 1;
  const pdHasPcp = !poolLaunch && strategy.deploy_type === "pd_cluster" && prefillPcp > 1;
  const deployment = pdHasPcp && pdPcpDeployment(recipe, hwProfile, hwProfileId, presetSelect);
  const ascendPdPcp = deployment?.router === "ascend";
  const nativePdPcp = pdHasPcp && !ascendPdPcp;
  const depRankFlag = (meta) => {
    if (meta.internalDp || (nativePdPcp && meta.nodes === 1)) return null;
    if (!externalDp) return "--data-parallel-start-rank";
    if (meta.dpSize === 1) return null;
    return meta.dpLocal === 1 ? "--data-parallel-rank" : "--data-parallel-start-rank";
  };
  if (pdRouter === "ascend" && !ascend) routerUnavailableReason = ascendReason;
  if (pdRouter === "motor" && !motor) routerUnavailableReason = motorReason;

  // One pool topology drives the node command, router endpoints and connector
  // metadata. Presets mount their role TP/PP here, before any of those consume it.
  const roleMeta = (role, pick) => {
    if (poolLaunch) return poolRoleMeta(preset, role, pdNodes?.[role]?.rank);
    const raw = pdNodes?.[role];
    const selected = typeof raw === "number" ? { nodes: raw } : raw || {};
    const presetRole = preset?.roles?.[role];
    const fail = (message) => { throw new RangeError(`PD ${role}: ${message}`); };
    const declaredDevices = presetRole?.devices;
    const fixedMode = fixedPdRoleMode(recipe, role, hwProfile, hwProfileId);
    const nodes = sharedNode ? 1 : selected.nodes ?? (hasDeviceList || hasPdInstances || fixedMode
      ? pdPoolDefaultNodes(recipe, role, hwProfile, hwProfileId, variant, declaredDevices) : (nodeCount > 1 ? 1 : 0));
    if (hasDeviceList && nodes < 1) fail("devices requires dedicated role nodes (nodes >= 1).");
    if (declaredDevices !== undefined && (!Array.isArray(declaredDevices) || !declaredDevices.length
        || !Number.isInteger(hwProfile.gpu_count) || declaredDevices.some((id) => !Number.isInteger(id) || id < 0 || id >= gpuCount)
        || new Set(declaredDevices).size !== declaredDevices.length)) {
      fail(`devices must be a non-empty list of unique integer IDs from 0 to ${gpuCount - 1}.`);
    }
    const allowed = pdPoolModes(recipe);
    const declaredMode = pdRoleParallelism(recipe, strategy, role, hwProfile, hwProfileId);
    const requested = selected.parallelism || declaredMode;
    const parallelism = allowed.includes(requested) ? requested : allowed[0];
    if (fixedMode && fixedMode !== parallelism) fail(`Structured DP requires the declared ${fixedMode.toUpperCase()} mode.`);
    const value = (key) => pdRoleValue(recipe, role, key, hwProfile, hwProfileId)
      ?? parallelSizeForHardware(strategy[role]?.[key], hwProfile, hwProfileId);
    const devicesPerNode = sharedNode ? gpuCount / 2 : (declaredDevices?.length ?? gpuCount);
    const poolGpus = nodes === 0 ? Math.floor(gpuCount / 2) : nodes * devicesPerNode;
    const pp = value("pp") ?? 1;
    const explicitDp = value("dp");
    const declaredPcp = value("pcp");
    const pcp = declaredPcp ?? 1;
    // TP declared for a preset's effective mode is authoritative. Older PD
    // strategy role widths size DEP ranks only; preserve those TP/TEP pools
    // unless the author declares a new structured context-parallel layout.
    let roleTp;
    const matchesPreset = parallelism === declaredMode
      && (parallelism === "dep" || presetRole?.nodes == null || presetRole.nodes === nodes);
    if (presetRole?.tp != null) {
      if (matchesPreset) roleTp = presetRole.tp;
    } else if (parallelism === "dep") {
      roleTp = value("tp");
    } else if (!sharedNode && devicesPerNode === gpuCount && declaredPcp != null && parallelism === declaredMode && inheritsStrategyTp(role, parallelism, nodes)) {
      roleTp = value("tp");
    }
    const tp = explicitDp != null ? value("tp") ?? poolGpus / (explicitDp * pp * pcp)
      : roleTp ?? (parallelism === "dep" ? 1 : poolGpus / (pp * pcp));
    const ascendPcpMp = ascendPdPcp && role === "prefill" && parallelism !== "dep";
    const failPlacement = (message) => {
      const authored = pdRoleNodes(recipe, role, hwProfile, hwProfileId);
      if (authored > 0 && nodes !== authored && (explicitDp != null || (ascendPcpMp && value("tp") != null))) {
        throw new IncompatiblePdNodeCount(role, authored, message);
      }
      fail(message);
    };
    if (sharedNode && nodesForStrategy(recipe, parallelism, devicesPerNode, hwProfileId) > 1) {
      fail(`shared_node assigns ${devicesPerNode} devices, below the ${parallelism.toUpperCase()} strategy minimum.`);
    }
    if (declaredDevices && nodesForStrategy(recipe, parallelism, devicesPerNode, hwProfileId) > nodes) {
      fail(`the selected ${poolGpus} devices are below the ${parallelism.toUpperCase()} strategy minimum.`);
    }
    if (!Number.isInteger(nodes) || nodes < 0 || !Number.isInteger(tp) || tp < 1 || !Number.isInteger(pp) || pp < 1
        || !Number.isInteger(pcp) || pcp < 1) {
      failPlacement("nodes, TP, PP and PCP must form a positive integer layout (nodes=0 denotes a shared node).");
    }
    if (pcp > 1 && role !== "prefill") fail("PCP is only supported on the Prefill pool.");
    if (hasPdInstances && nodes < 1) fail("independent instances require dedicated nodes per instance.");
    const currentNode = sharedNode ? 0 : Math.max(0, Math.min(Math.max(1, nodes) - 1, pick?.rank ?? selected.rank ?? 0));
    if (hasPdInstances && !Number.isInteger(currentNode)) fail("independent instances require an integer node rank.");
    const devices = sharedNode ? Array.from({ length: devicesPerNode }, (_, i) => role === "prefill" ? i : i + devicesPerNode) : declaredDevices;
    const common = { nodes, parallelism, tp, pcp, pp, poolGpus, currentNode, ...(devices && { devices }) };
    if (presetRole?.instances) {
      const count = presetRole.instances.length;
      const selectedInstance = pick?.instance ?? selected.instance ?? 0;
      const index = Math.max(0, Math.min(count - 1, Number.isInteger(selectedInstance) ? selectedInstance : 0));
      Object.assign(common, { instanceCount: count, currentInstance: index, engineId: presetRole.instances[index].engine_id ?? `${role}-${index}` });
    }
    if (explicitDp != null || ascendPcpMp) {
      const dp = explicitDp ?? 1;
      if (nodes < 1 || !Number.isInteger(currentNode)) fail("Structured topology requires physical nodes and an integer node rank.");
      if (dp > 1 && parallelism !== "dep") fail("DP > 1 requires DEP mode.");
      if (explicitDp != null && (pdRouter === "dynamo" || pdRouter === "smg")) fail("Structured DP requires the Ascend or vLLM Router.");
      const lb = value("data_parallel_lb") ?? (externalDp ? "external" : "internal");
      if (dp > 1 && lb === "external" && recipe.model?.architecture === "dense") fail("External DP requires a MoE model.");
      let topology;
      try {
        topology = resolveInstanceTopology({ dp, pp, pcp, tp, nodes, devicesPerNode, architecture: recipe.model?.architecture });
      } catch (error) {
        failPlacement(error.message);
      }
      const { dpLocal, nodesPerReplica } = topology;
      const startsReplica = currentNode % nodesPerReplica === 0;
      const startRank = Math.floor(currentNode / nodesPerReplica) * dpLocal;
      const mp = nodesPerReplica > 1;
      const internalDp = lb === "internal";
      const external = parallelism === "dep" && dp > 1 && !internalDp;
      const loadBalanceFlag = external
        ? (dpLocal > 1 ? "--data-parallel-multi-port-external-lb" : "--data-parallel-external-lb") : null;
      const rankFlag = external && dpLocal === 1 ? "--data-parallel-rank"
        : external || (parallelism === "dep" && internalDp && currentNode > 0) ? "--data-parallel-start-rank" : null;
      const headless = !startsReplica || (internalDp && currentNode > 0);
      return { ...common, dpLocal, dpSize: dp, startRank, internalDp,
        instanceTopology: topology, structuredLaunch: { mp, headless, loadBalanceFlag, rankFlag, external } };
    }
    const internalDp = routerKey === "ascend" && parallelism === "dep"
      && pdRoleValue(recipe, role, "data_parallel_lb", hwProfile, hwProfileId) === "internal";
    if (ascendPdPcp && role === "prefill" && internalDp) fail("Ascend PCP in legacy DEP mode requires external load balancing.");
    if (nativePdPcp && nodes < 1) fail("Native PCP requires dedicated role nodes.");
    if (parallelism !== "dep" && (roleTp != null || nativePdPcp)
        && (tp * pp * pcp > poolGpus || (tp * pp * pcp) % Math.max(1, nodes) !== 0)) {
      fail("TP × PP × PCP must fit evenly across the selected pool nodes.");
    }
    if (internalDp && nodes !== 1) fail("data_parallel_lb: internal requires one dedicated node. Use external for multiple nodes.");
    if (parallelism === "dep") {
      if (pp !== 1 || tp * pcp > devicesPerNode || devicesPerNode % (tp * pcp)) fail("DEP requires PP1 and TP × PCP that divides the devices per node.");
      if (externalDp && (nodes < 1 || recipe.model?.architecture === "dense")) fail("external DEP requires a MoE model and dedicated role nodes.");
    }
    const dpLocal = parallelism === "dep" ? devicesPerNode / (tp * pcp) : 0;
    const dpSize = parallelism === "dep" ? Math.max(1, nodes) * dpLocal : 1;
    if (pdHasPcp && !Number.isInteger(currentNode)) fail("PCP requires an integer node rank.");
    return { ...common, dpLocal, dpSize, startRank: currentNode * dpLocal, internalDp };
  };

  // PD KV transfer connector: the pick when this hardware and router can run
  // it, else the default, with the reason surfaced as for the router.
  let pdConnectorSel = strategy.deploy_type === "pd_cluster" ? pdConnectorKey(strategy, pdConnectorPick) : null;
  let pdConnectorUnavailable = null;
  if (pdConnectorSel && pdConnectorPick && pdConnectorSel === pdConnectorPick) {
    pdConnectorUnavailable = (pdConnectorSel === "mooncake_ascend"
      && ascendPdUnavailableReason(strategy, hwProfile, presetSelect, "pd_connector"))
      || pdConnectorUnavailableReason(strategy.connectors[pdConnectorSel], hwProfile, motor ? "motor" : routerKey);
    if (pdConnectorUnavailable) pdConnectorSel = pdConnectorKey(strategy);
  }
  const pdConnector = pdConnectorSel ? strategy.connectors[pdConnectorSel] : null;
  if (hasPdInstances) {
    if (routerKey !== instanceTransfer.router || pdConnectorSel !== instanceTransfer.connector) {
      throw new RangeError("PD instances require the Ascend router and Mooncake (Ascend) connector.");
    }
    for (const role of ["prefill", "decode"]) {
      const instances = preset.roles[role]?.instances;
      if (instances === undefined) continue;
      if (!Array.isArray(instances) || !instances.length) throw new RangeError(`PD ${role}.instances must be a non-empty list.`);
      for (const [index, instance] of instances.entries()) {
        const errors = validatePdInstanceDelta(instance);
        if (errors.length) throw new RangeError(`PD ${role}.instances[${index}]: ${errors.join(", ")}`);
      }
    }
  }
  if (pdHasPcp) {
    if (!deployment || routerKey !== deployment.router || pdConnectorSel !== deployment.connector
        || (pdRouter && !motor && pdRouter !== routerKey) || (pdConnectorPick && pdConnectorPick !== pdConnectorSel)) {
      throw new RangeError(ascendPdPcp ? "PD prefill: Ascend PCP requires an Ascend Router and Mooncake preset."
        : "PD prefill: native PCP requires vLLM Router with the NIXL connector.");
    }
    if (kvOffload && kvOffload !== "off") throw new RangeError(`PD prefill: ${deployment.offloadReason}`);
  }
  // The transfer config a composed KV tier wraps: Dynamo workers carry their
  // own (kv_both) NIXL config, everyone else the selected connector's.
  const pdTransferConfig = (role) => (dynamo ? kvOptionConfig(dynamo[role] && { args: dynamo[role].vllm_args }) : null)
    ?? pdConnector?.[role]?.config ?? null;

  // The composing option, resolved for this hardware first (as the builder
  // does) so a `hardware_overrides` entry that touches a gating key gates the
  // same way in both, then behind all four gates (strategy, recipe opt-in,
  // brand, install path) and shared by args/env/companion emission.
  const kvOptHw = resolveKvOffloadOption(taxonomy?.kv_offload?.[kvOffload], hwProfile, hwProfileId);
  const kvOpt = kvOptHw && !kvOptHw.requires_pool_preset
    && isKvOffloadAllowedForStrategy(kvOptHw, strategyName, strategy)
    && isKvOffloadSupportedForRecipe(kvOptHw, kvOffload, recipe)
    && isKvOffloadBrandSupported(kvOptHw, hwProfile, hwProfileId)
    && isKvOffloadInstallable(kvOptHw, recipe, variant, hwProfile, hwProfileId)
    ? kvOptHw
    : null;

  // kv composition only: instance count + which instance's command is being
  // rendered (0-based — affects the multi-node --master-addr naming below).
  // `kvInstances` accepts a bare count or { count, current }.
  const kvInstObj = (kvInstances && typeof kvInstances === "object")
    ? kvInstances
    : { count: kvInstances };
  const kvInstanceCount = (typeof kvInstObj.count === "number" && kvInstObj.count >= 1)
    ? Math.floor(kvInstObj.count)
    : (kvStoreStrat?.default_instances || 2);
  const kvCurrentInstance = Math.max(0, Math.min(kvInstanceCount - 1, kvInstObj.current ?? 0));
  // KV-store and PD-connector installs may be brand-keyed ({ nvidia, amd }) — Mooncake
  // ships a CUDA wheel and a separate ROCm build. Other brands
  // (Intel CPU, Google TPU) have no wheel at all → null, never a silent
  // fall-through to the CUDA build (they're gated out upstream by
  // isKvStoreBrandSupported, this is defense in depth).
  const resolveBrandInstall = (raw) => {
    if (raw && typeof raw === "object" && !Array.isArray(raw)) {
      const key = hwProfile?.brand === "AMD" ? "amd"
        : hwProfile?.brand === "NVIDIA" ? "nvidia"
        : null;
      return key ? (raw[key] || null) : null;
    }
    return raw || null;
  };

  // A DCP pick applies to every role. A PCP preset can still start with
  // distinct per-role defaults, e.g. a DCP4 NIXL producer and DCP1 consumer.
  let dcpState;
  function getDcp() {
    if (poolLaunch) return null;
    if (dcpState !== undefined) return dcpState;
    const sizes = dcpSizesFor(recipe, hwProfile, hwProfileId);
    if (!sizes.length) return (dcpState = null);
    const pd = strategy.deploy_type === "pd_cluster";
    const raws = (pd ? ["prefill", "decode"] : [null]).map((role) =>
      buildArgsRaw(role, !pd && strategy.deploy_type === "multi_node" && nodeCount > 1 ? "head" : null));
    const tps = raws.map((a) => Number(lastFlagValue(a, "--tensor-parallel-size")) || 1);
    const matchTp = recipe.decode_context_parallel.match_tp === true;
    const pcps = pd ? [prefillPcp, 1] : [nativePcp];
    const hasPcp = pcps.some((n) => n > 1);
    function allowsDcp(size, i) {
      const tp = tps[i], pcp = pcps[i];
      if (ascendPdPcp && raws.some((args) => transferConnectorOf(args) === "MooncakeHybridConnector")) return false;
      if (matchTp && size !== tp) return false;
      if (!supportsDcpSize({ tp, pcp }, size)) return false;
      if (pcp === 1) return true;
      const backend = lastFlagValue(raws[i], "--dcp-comm-backend") ?? recipe.decode_context_parallel.comm_backend;
      if ((nativePcp > 1 || nativePdPcp) && backend && backend !== "ag_rs") return false;
      if (nativePdPcp) return tp === 1 && size === pcp;
      return true;
    }
    const allowed = sizes.filter((n) => tps.every((_, i) => allowsDcp(n, i)));
    const defaults = raws.map((args, i) => {
      const size = Number(lastFlagValue(args, "--decode-context-parallel-size"));
      return sizes.includes(size) && allowsDcp(size, i) ? size : 0;
    });
    const sameDefault = defaults.every((size) => size === defaults[0]);
    const roleDefaults = !sameDefault && pd && hasPcp ? { prefill: defaults[0], decode: defaults[1] } : null;
    const baseline = sameDefault ? defaults[0] : (roleDefaults ? null : 0);
    const selected = dcpSize === 1 ? 0 : allowed.includes(dcpSize) ? dcpSize : baseline;
    return (dcpState = { sizes: allowed, baseline, selected, tp: tps,
      ...(hasPcp && { pcp: pcps }), ...(roleDefaults && { roleDefaults }) });
  }
  dcpOut.get = getDcp;
  function buildArgs(roleOverride, nodeRole, nodeRank = 1, pick) {
    let args = buildArgsRaw(roleOverride, nodeRole, nodeRank, { pick });
    const dcp = getDcp();
    if (dcp) {
      const size = dcp.selected ?? dcp.roleDefaults[roleOverride];
      args = applyDcpSize(args, size, recipe.decode_context_parallel.comm_backend);
    }
    if (instanceTopology) checkStandaloneDcp(args, instanceTopology);
    return args;
  }

  // Helper to merge args. `nodeRole` selects the multi-node shape ("head" =
  // rank 0 / "worker" = a follower); `nodeRank` is which follower — the
  // zero-based node index that feeds --node-rank (TP/TEP/PP) or the
  // --data-parallel-start-rank offset (DEP). Defaults to 1, the first follower,
  // so existing two-node callers are unchanged.
  function buildArgsRaw(roleOverride, nodeRole, nodeRank = 1, { pick, poolProcess } = {}) {
    const mpRank = nodeRole === "worker" ? Math.max(1, nodeRank) : 0;
    let args = [];

    // Order:
    // 1. base_args         (trust-remote-code, required flags)
    // 2. variant           (quantization flags)
    // 3. strategy cluster  (parallelism — strategy.vllm_args + -tp/-dp grouped together)
    // 4. strategy_override (recipe's per-strategy tweaks)
    // 5. hardware_override (per-generation tweaks)
    // 6. advanced          (user-picked perf flags)
    // 7. features          (tool_calling, reasoning, mtp — last for readability)

    // 1. base_args
    args.push(...(variant.base_args ?? recipe.model?.base_args ?? []));

    // 2. Variant extra args
    if (variant.extra_args) args.push(...variant.extra_args);
    if (variantHardwareOverride?.extra_args) {
      args.push(...variantHardwareOverride.extra_args);
    }

    // 3. Strategy args + parallel size (grouped together so -tp/-dp sits next to -ep etc.)
    //    Stripping `remove_args` here leaves anything emitted later free to
    //    put the flag back under the usual last-wins rule.
    if (strategy.remove_args?.length) {
      const kept = stripArgs(args, strategy.remove_args);
      args.length = 0;
      args.push(...kept);
    }
    if (strategy.deploy_type !== "pd_cluster") {
      if (strategy.vllm_args) {
        // DEP declares hybrid LB in the catalog. Internal LB replaces this default.
        const strategyArgs = internalMultiNodeDp || instanceTopology
          ? strategy.vllm_args.filter((arg) => arg !== "--data-parallel-hybrid-lb")
          : strategy.vllm_args;
        args.push(...strategyArgs);
      }
    } else if (roleOverride) {
      const roleArgs = strategy[roleOverride]?.vllm_args;
      if (roleArgs) args.push(...(poolProcess?.headless && poolProcess.http_port == null ? stripArgs(roleArgs, ["--port"]) : roleArgs));
      const transfer = pdConnector?.[roleOverride]?.config;
      if (transfer) args.push("--kv-transfer-config", JSON.stringify(transfer));
    }
    // Dynamo role args (--disaggregation-mode + its kv_both Nixl config)
    // follow the native ones so the connector swap wins the last-wins dedupe.
    if (dynamo && roleOverride && dynamo[roleOverride]?.vllm_args) {
      args.push(...dynamo[roleOverride].vllm_args);
    }
    const parallelFlag = strategy.parallel_flag || "--tensor-parallel-size";
    const isMulti = strategy.deploy_type === "multi_node" && nodeCount > 1;
    const localDpFlag = /^(--data[-_]parallel[-_]size[-_]local|-dpl)(=|$)/;
    const isPdMulti = strategy.deploy_type === "pd_cluster" && nodeCount > 1;
    // Multi-node rendezvous host. When Mooncake composes with a multi-node
    // strategy, each instance's head is the same host the router lists as
    // $VLLM_INSTANCE_N — reuse that name so one Endpoints value feeds both.
    // With a single instance there is no router (and no INSTANCE naming), so
    // it falls back to the plain multi-node convention: $HEAD_IP.
    const mpMasterAddr = kvComposing && kvInstanceCount > 1
      ? `$VLLM_INSTANCE_${kvCurrentInstance + 1}`
      : "$HEAD_IP";

    const instanceArgs = instanceTopology && standaloneNodeArgs(instanceTopology, standaloneNodes, mpRank, mpMasterAddr);
    if (instanceArgs) {
      args.push(...instanceArgs);
    } else if (isMulti && parallelFlag === "--data-parallel-size") {
      // Keep strategy precedence and argument order; fill the derived values
      // from the final local DP after all overrides and preset edits below.
      args.push("--data-parallel-size", "{dp_size}");
      args.push("--data-parallel-size-local", String(gpuCount));
      args.push("--data-parallel-address", mpMasterAddr);
      if (nodeRole === "worker") args.push("--data-parallel-start-rank", "{dp_start_rank}");
    } else if (isMulti && strategy.parallelism === "tp_pp") {
      // TP inside each node, PP across nodes. Cross-node traffic flows through
      // the PP stage boundaries only — much less bandwidth than pure TP across
      // nodes. Suited for very large models on commodity inter-node links.
      args.push("--tensor-parallel-size", String(gpuCount));
      args.push("--pipeline-parallel-size", String(nodeCount));
      args.push("--nnodes", String(nodeCount));
      args.push("--node-rank", String(mpRank));
      args.push("--master-addr", mpMasterAddr);
      if (mpRank > 0) args.push("--headless");
    } else if (isMulti && strategy.parallelism === "tp_dp") {
      // Default to full-node TP and one local replica at the same priority.
      args.push("--tensor-parallel-size", String(gpuCount));
      args.push("--data-parallel-size", "{dp_size}");
      args.push("--data-parallel-size-local", "1");
      args.push("--data-parallel-address", mpMasterAddr);
      if (nodeRole === "worker") args.push("--data-parallel-start-rank", "{dp_start_rank}");
    } else if (isMulti) {
      // Multi-node TP/TEP via vLLM multiprocessing (mp) backend:
      // TP spans all GPUs in the cluster; every node runs the same command,
      // varying only --node-rank and (for rank > 0) --headless.
      const tp = strategyTp ?? Math.max(1, Math.floor(totalGpus / nativePcp));
      args.push("--tensor-parallel-size", String(tp));
      args.push("--nnodes", String(nodeCount));
      args.push("--node-rank", String(mpRank));
      args.push("--master-addr", mpMasterAddr);
      if (mpRank > 0) args.push("--headless");
    } else if (poolProcess) {
      args.push(...poolProcessFlags(preset, roleOverride, poolProcess));
    } else if (strategy.deploy_type === "pd_cluster") {
      // PD splits inference across separate prefill and decode pools.
      //
      // New model (per-role nodes + parallelism):
      //   pdNodes = { prefill: {nodes, rank, parallelism?}, decode: {…} }
      //   parallelism precedence: pdNodes (UI pill) → strategy_overrides →
      //     strategy YAML → "tp". Modes: "tp" | "tep" | "dep".
      //   role config (strategy_overrides.pd_cluster.<role>):
      //     parallelism: "tp" | "tep" | "dep"  (default: "tp")
      //     tp:          <int>                  (default: 1 for dep, poolGpus for tp)
      //     parallel_flag: "--…"                (last-resort override)
      //
      // Legacy fallback (no selection):
      //   - nodeCount===1 → both roles on one node, TP=gpuCount/2 each (50/50)
      //   - nodeCount===2 → one full node per role, TP=gpuCount each
      const roleKey = roleOverride;
      const meta = roleMeta(roleKey, pick);
      const roleCfg = strategy[roleKey] || {};
      const soRoleCfg = recipe.strategy_overrides?.[strategyName]?.[roleKey] || {};
      if (meta.structuredLaunch) {
        const { mp, headless, rankFlag, loadBalanceFlag } = meta.structuredLaunch;
        args.push("--tensor-parallel-size", String(meta.tp));
        if (meta.pp > 1) args.push("--pipeline-parallel-size", String(meta.pp));
        if (meta.pcp > 1) args.push("--prefill-context-parallel-size", String(meta.pcp));
        if (meta.parallelism === "dep") {
          const rpcPort = sharedNode ? (roleKey === "prefill" ? "13345" : "13346") : `$${roleKey.toUpperCase()}_DP_RPC_PORT`;
          args.push("--data-parallel-size", String(meta.dpSize), "--data-parallel-size-local", String(meta.dpLocal),
            "--data-parallel-address", roleHost(roleKey, meta), "--data-parallel-rpc-port", rpcPort);
          if (rankFlag) args.push(rankFlag, String(meta.startRank));
          if (loadBalanceFlag) args.push(loadBalanceFlag);
        }
        if (meta.parallelism !== "tp") args.push("--enable-expert-parallel");
        if (mp) args.push("--nnodes", String(meta.nodes), "--node-rank", String(meta.currentNode),
          "--master-addr", roleHost(roleKey, meta), "--distributed-executor-backend", "mp", "--data-parallel-backend", "mp");
        if (headless) args.push("--headless");
      } else if (meta.parallelism === "dep") {
        if (pdRoleValue(recipe, roleKey, "tp", hwProfile, hwProfileId) !== undefined || roleCfg.tp !== undefined) {
          args.push("--tensor-parallel-size", String(meta.tp));
        }
        if (meta.pcp > 1) args.push("--prefill-context-parallel-size", String(meta.pcp));
        args.push("--data-parallel-size", String(meta.dpSize));
        args.push("--data-parallel-size-local", String(meta.dpLocal));
        // Native external-LB supervises one HTTP server per local rank. With
        // local DP1, the rank flag selects that server; start-rank implies hybrid.
        // A global DP1 pool is an ordinary TP/EP service, without an LB rank.
        // Internal LB keeps one HTTP entry, so no rank/LB-mode flag is emitted.
        const rankFlag = depRankFlag(meta);
        if (rankFlag) args.push(rankFlag, String(meta.startRank));
        args.push("--data-parallel-address", roleHost(roleKey, meta));
        const rpcPort = sharedNode ? (roleKey === "prefill" ? "13345" : "13346") : `$${roleKey.toUpperCase()}_DP_RPC_PORT`;
        args.push("--data-parallel-rpc-port", rpcPort);
        if (!meta.internalDp && externalDp && meta.dpSize > 1) {
          args.push(meta.dpLocal > 1 ? "--data-parallel-multi-port-external-lb" : "--data-parallel-external-lb");
        } else if (!externalDp && !meta.internalDp && meta.nodes > 1) {
          args.push("--data-parallel-hybrid-lb");
        }
        args.push("--enable-expert-parallel");
      } else {
        const roleParallelFlag = soRoleCfg.parallel_flag || roleCfg.parallel_flag || strategy.parallel_flag || "--tensor-parallel-size";
        args.push(roleParallelFlag, String(meta.tp));
        if (meta.pcp > 1) args.push("--prefill-context-parallel-size", String(meta.pcp));
        if (meta.pp > 1) args.push("--pipeline-parallel-size", String(meta.pp));
        if (meta.parallelism === "tep") args.push("--enable-expert-parallel");
        if (meta.nodes > 1) {
          args.push("--nnodes", String(meta.nodes));
          args.push("--node-rank", String(meta.currentNode));
          args.push("--master-addr", roleHost(roleKey, meta));
          if (meta.currentNode > 0) args.push("--headless");
        }
      }
    } else if (strategy.parallelism === "dpa_tp") {
      // One attention replica with a private KV cache per GPU; the experts
      // shard across the ranks because `remove_args` drops EP.
      args.push("--data-parallel-size", String(gpuCount));
      args.push("--tensor-parallel-size", "1");
    } else {
      // Single-node TP / TEP / DEP. `singleNodeTp` equals `gpuCount` for
      // everything except single_node_tp with a recipe-declared
      // `strategy_overrides.single_node_tp.tp`. Always emit the flag — the
      // command builder's contract is "what you declare is what you see", so
      // hiding TP=1 because it matches vLLM's default would break the
      // declarative mapping and leave the user guessing what's active.
      args.push(parallelFlag, String(singleNodeTp));
    }
    if (!instanceArgs && nativePcp > 1) args.push("--prefill-context-parallel-size", String(nativePcp));

    // 4. Strategy overrides from recipe
    //    Accept both `extra_args` (recipe convention) and `vllm_args` (strategy
    //    YAML convention) — some recipes mirror the strategy's role schema.
    const so = recipe.strategy_overrides?.[strategyName];
    if (so) {
      if (roleOverride) {
        const roleOv = so[roleOverride];
        if (roleOv?.extra_args) args.push(...roleOv.extra_args);
        if (roleOv?.vllm_args)  args.push(...roleOv.vllm_args);
      } else {
        if (so.extra_args) args.push(...so.extra_args);
        if (so.vllm_args)  args.push(...so.vllm_args);
      }
    }

    // 5. Hardware overrides
    //    Generation-specific (hopper/blackwell/amd) with a brand-wide `nvidia:`
    //    fallback that applies the same tweaks to every NVIDIA GPU without
    //    duplicating hopper and blackwell blocks. Three layers for a generation:
    //
    //      recipe.hardware_overrides.<gen>            — baseline for ALL variants
    //      variants.<v>.hardware_overrides.<gen>      — per-variant ADDITIVE delta
    //      strategy_overrides.<s>.hardware_overrides.<gen> — per-strategy REPLACE
    //      strategy_overrides.<s>.hardware_overrides.<gpu> — exact-GPU ADDITIVE delta
    //
    //    The strategy layer is authoritative: when it declares an override for
    //    this generation it REPLACES both the recipe baseline and the variant
    //    delta (e.g. single_node_tp keeps the FP4 indexer cache but drops the
    //    MoE mega-kernel on Blackwell). Otherwise the recipe baseline applies to
    //    every variant and the variant's own generation block layers on top —
    //    a per-variant delta rather than a wholesale swap. Example: on Blackwell
    //    the recipe adds the FP4 indexer cache for every variant, then the FP8
    //    checkpoints add `--moe-backend deep_gemm_mega_moe` (an FP8-only MoE
    //    kernel) via their variant block while the NVFP4 checkpoint adds
    //    nothing. Unlike the top-level variant `extra_args` (step 2), the
    //    generation HO applies to the `default` variant too — it's hardware-
    //    conditional config, not a checkpoint delta.
    //    Family keys resolve through `hardwareOverrideEntries` (arch >
    //    generation > brand > `default`); exact-GPU keys at every level are
    //    additive and applied after the family layer.
    const recipeHo = hardwareOverrideEntries(recipe.hardware_overrides, hwProfile, hwProfileId);
    const strategyHo = hardwareOverrideEntries(so?.hardware_overrides, hwProfile, hwProfileId);
    const familyArgs = strategyHo.general
      ? strategyHo.general.extra_args || []
      : [
        ...(recipeHo.general?.extra_args || []),
        ...(hardwareOverrideEntries(variant?.hardware_overrides, hwProfile, hwProfileId).general?.extra_args || []),
      ];
    args.push(...familyArgs);
    // Exact-GPU recipe, strategy and role tweaks are a final, additive layer.
    // They handle exceptions within one generation without replacing its
    // baseline. The variant's exact-GPU entry is emitted with the variant's
    // own args in step 2; a flag of it that a family entry above set to
    // another value is emitted again here so the exact value wins.
    args.push(...exactArgsOverFamily(variantHardwareOverride?.extra_args, familyArgs));
    if (recipeHo.exact?.extra_args) args.push(...recipeHo.exact.extra_args);
    if (strategyHo.exact?.extra_args) args.push(...strategyHo.exact.extra_args);
    const roleExactHo = roleOverride
      ? so?.[roleOverride]?.hardware_overrides?.[hwProfileId]
      : null;
    if (roleExactHo?.extra_args) args.push(...roleExactHo.extra_args);

    // 6. Advanced tuning args (from UI's Advanced panel)
    if (advancedArgs && advancedArgs.length) args.push(...advancedArgs);

    // 7. Features last — tool_calling, reasoning, mtp, etc.
    //    A feature can declare per-generation overrides under
    //    `hardware_overrides.<key>.args` keyed by exact GPU id, generation or
    //    brand; when present they REPLACE the feature's default args (not
    //    merged), so a recipe can ship different spec-decoding configs for
    //    hopper vs blackwell — or for one GB10 box — without dedupe gymnastics.
    for (const f of enabledFeatures || []) {
      const feat = recipe.features?.[f];
      if (!feat) continue;
      if (!isFeatureAllowedForStrategy(feat, strategyName)) continue;
      if (!isFeatureSupportedOnHardware(feat, hwProfile, hwProfileId)) continue;
      // A companion-backed feature can't render its helper inside the
      // Mooncake deployment shell (companion tabs are a single-node-block
      // concept), so its args are skipped too — args and companion always
      // gate together, never a command that references an unstarted process.
      if (kvComposing && feat.companion?.command) continue;
      // Single-select sub-modes: the feature declares `modes` and the user
      // picks one (spec_decoding → MTP / DFlash / DSpark). Emit only the
      // effective mode's args — resolveModeKey honours variant + hardware
      // availability and falls back when the selection isn't valid here.
      if (feat.modes && typeof feat.modes === "object") {
        const modeKey = resolveModeKey(feat, f, variant, variantKey, hwProfile, hwProfileId, featureModes?.[f]);
        const mode = modeKey ? feat.modes[modeKey] : null;
        if (mode) {
          const modeHo = hardwareKeyedValue(mode.hardware_overrides, hwProfile, hwProfileId);
          const modeArgs = modeHo?.args ?? mode.args;
          if (modeArgs) args.push(...modeArgs);
        }
        continue;
      }
      const featHo = hardwareKeyedValue(feat.hardware_overrides, hwProfile, hwProfileId);
      const featArgs = featHo?.args ?? feat.args;
      if (featArgs) args.push(...featArgs);
    }
    // A fixed pool layout can qualify a different scalar for an enabled
    // feature (e.g. a parser or a per-role speculative configuration).
    if (poolProcess) args.push(...(preset.args || []), ...(preset.roles[roleOverride].args || []), ...(poolProcess.args || []));

    // 8. Composing KV offload (taxonomy.kv_offload.<key>) — the option's
    //    --kv-transfer-config is appended last so it wins the last-wins
    //    dedupe over any earlier occurrence. `kvOpt` is pre-gated above.
    if (kvOpt && strategy.deploy_type !== "pd_cluster") {
      args.push(...(kvOpt.args || []));
    }
    if (singlePool) {
      // Canonicalize aliases before the usual preset JSON edits and last-wins
      // dedupe so a recipe's previous transfer config cannot survive beside it.
      args = args.flatMap((arg) => {
        const match = /^--kv[-_]transfer[-_]config(?:=(.*))?$/s.exec(arg);
        return match ? (match[1] === undefined ? ["--kv-transfer-config"] : ["--kv-transfer-config", match[1]]) : [arg];
      });
      args.push("--kv-transfer-config", JSON.stringify(singleEnginePoolConnector(preset)));
    }
    // Mooncake composes the same way on any non-PD serving strategy: the
    // MooncakeStoreConnector config appends after the strategy/feature args
    // so its --kv-transfer-config wins the last-wins dedupe. Parallelism
    // stays whatever the strategy emitted above — the KV layer is orthogonal.
    if (kvComposing) {
      args.push(...(kvStoreStrat.vllm?.vllm_args || []));
    }
    // Mooncake × pd_cluster: the kv_store YAML's `pd.<role>.tier`
    // (MooncakeStoreConnector) joins the role's transfer connector in a
    // MultiConnector, which replaces (last-wins) the plain transfer config.
    if (strategy.deploy_type === "pd_cluster" && roleOverride
        && kvStoreStrat?.pd?.[roleOverride]?.tier) {
      args.push("--kv-transfer-config", JSON.stringify(multiConnector([
        pdTransferConfig(roleOverride),
        kvStoreStrat.pd[roleOverride].tier,
      ])));
    }
    // A composing KV-offload option that declares `pd.roles` (Simple CPU
    // offload: prefill only) joins those roles' transfer connector the same way.
    const pdTier = strategy.deploy_type === "pd_cluster" && roleOverride
      && kvOpt?.pd?.roles?.includes(roleOverride) ? kvOptionConfig(kvOpt) : null;
    if (pdTier) {
      args.push("--kv-transfer-config", JSON.stringify(multiConnector([pdTransferConfig(roleOverride), pdTier])));
    }

    // 9. A feature's `kv_connector` (HiSparse) joins the --kv-transfer-config
    //    built above instead of replacing it: after the PD transfer connector,
    //    before any KV offload tier. Under PD it joins its `pd_roles` (default all).
    const featureConnectors = (enabledFeatures || []).map((f) => recipe.features?.[f])
      .filter((feat) => feat?.kv_connector
        && isFeatureAllowedForStrategy(feat, strategyName)
        && isFeatureSupportedOnHardware(feat, hwProfile, hwProfileId)
        && (strategy.deploy_type !== "pd_cluster" || !feat.pd_roles || feat.pd_roles.includes(roleOverride)))
      .map((feat) => featureConnector(feat, args, hwProfile, hwProfileId));
    if (featureConnectors.length) {
      args = args.flatMap((arg) => {
        const match = /^--kv[-_]transfer[-_]config(?:=(.*))?$/s.exec(arg);
        return match ? (match[1] === undefined ? ["--kv-transfer-config"] : ["--kv-transfer-config", match[1]]) : [arg];
      });
      args.push("--kv-transfer-config", JSON.stringify(withFeatureConnectors(rawTransferConfigOf(args), featureConnectors, strategy.deploy_type === "pd_cluster")));
    }

    // Dynamo workers serve no HTTP of their own (the frontend does), so drop
    // flags like --port whichever layer emitted them.
    let out = dynamo?.remove_args?.length ? stripArgs(args, dynamo.remove_args) : args;
    if (poolProcess) out = normalizePcpArgs(out, ascendPcpRoleFlags);
    // 9. The active preset's `remove_args` / `json_args` (recipe-presets.js),
    //    after every layer so they also reach feature and KV-offload flags
    //    (e.g. num_speculative_tokens inside --speculative-config).
    const ops = recipe._presetOps;
    const pdMeta = roleOverride && strategy.deploy_type === "pd_cluster" ? roleMeta(roleOverride, pick) : null;
    const instanceMeta = pdMeta?.instanceCount ? pdMeta : null;
    const instance = instanceMeta && preset.roles[roleOverride].instances[instanceMeta.currentInstance];
    const instanceHead = instanceMeta && roleHost(roleOverride, instanceMeta);
    if (hasPdInstances && roleOverride) out = normalizePcpArgs(out, ascendPcpRoleFlags);
    if (ops || instance) {
      const editOnly = toggleOwnedFlags(recipe, taxonomy);
      // An edit to a connector this configuration doesn't compose (the
      // preset's Mooncake tier while KV Offload is off) is skipped and
      // reported, not fatal: the builder renders that state before it applies
      // the preset's `select`. Ascend keeps the error, which it surfaces as a
      // deployment error below.
      const missing = ascend ? undefined : presetWarnings;
      try {
        out = applyPresetArgOps(out, ops?.all, editOnly, missing);
        out = applyPresetArgOps(out, ops?.roles?.[roleOverride], editOnly, missing);
        if (instance) {
          // Apply the instance delta after every role edit. Normalize a port
          // written as --port=N before removing it or resolving router URLs.
          out = normalizePcpArgs([...out, ...(instance.args || [])], ascendPcpRoleFlags);
          out = applyPresetArgOps(out, instance, editOnly, missing);
        }
      } catch (error) {
        if (ascend && roleOverride && /^json_args: --kv[-_]transfer[-_]config\b/.test(error.message)) {
          throw new RangeError(`PD ${roleOverride}: ${error.message}`);
        }
        throw error;
      }
    }
    if (!instanceArgs && isMulti && (strategy.parallelism === "tp_dp" || parallelFlag === "--data-parallel-size")) {
      // Only fill surviving strategy placeholders: never restore a flag
      // removed by a preset or override a later explicit global DP/rank.
      const localIndex = out.findLastIndex((arg) => localDpFlag.test(arg));
      const raw = localIndex < 0 ? NaN : Number(out[localIndex].split("=")[1] ?? out[localIndex + 1]);
      const localDp = Number.isInteger(raw) && raw > 0 ? raw : (strategy.parallelism === "tp_dp" ? 1 : gpuCount);
      out = out.map((arg) => arg === "{dp_size}" ? String(nodeCount * localDp)
        : arg === "{dp_start_rank}" ? String(mpRank * localDp) : arg);
      if (internalMultiNodeDp) {
        const flags = parallelArgValues(out);
        const conflict = ["--data-parallel-hybrid-lb", "--data-parallel-external-lb", "--data-parallel-multi-port-external-lb",
          "--data-parallel-rank"].find((flag) => flags.has(flag));
        if (conflict) throw new RangeError(`${strategyName}: ${conflict} conflicts with data_parallel_lb: internal.`);
        if (mpRank === 0 && (flags.has("--headless") || flags.has("--data-parallel-start-rank"))) {
          throw new RangeError(`${strategyName}: the internal DP head must serve requests without --headless or --data-parallel-start-rank.`);
        }
        if (mpRank > 0) {
          if (Number(flags.get("--data-parallel-start-rank")) !== mpRank * localDp) {
            throw new RangeError(`${strategyName}: internal DP node ${mpRank} requires --data-parallel-start-rank ${mpRank * localDp}.`);
          }
          if (!flags.has("--headless")) out.push("--headless");
        }
      }
    }
    if (instanceArgs) {
      out = checkStandaloneNodeArgs(out, instanceArgs, instanceTopology, standaloneNodes);
    } else if (nativePcpDeclaration !== undefined || (strategyName === "multi_node_tp" && strategyTp !== undefined)) {
      let declaredTp = strategyTp;
      if (strategyName === "single_node_tp") {
        declaredTp = nativePcp > 1 ? parallelSizeForHardware(variant.tp, hwProfile, hwProfileId) ?? strategyTp : undefined;
      }
      out = nativePcpArgs(out, nativePcpDeclaration, declaredTp, isMulti ? nodeCount : 1, mpRank, gpuCount);
    }
    const assignedDevices = roleOverride && (sharedNode || preset?.roles?.[roleOverride]?.devices !== undefined);
    if (pdMeta?.structuredLaunch) out = normalizePcpArgs(out, structuredPdFlags);
    else if ((pdHasPcp || sharedNode || hasDeviceList) && roleOverride) out = normalizePcpArgs(out, ascendPdPcp || assignedDevices ? ascendPcpRoleFlags : pcpRoleFlags);
    // Check the final Ascend transfer config after normal catalog composition
    // and preset edits, without restricting the implementation name.
    if (ascend && roleOverride) {
      out = out.map((arg) => typeof arg === "string" && arg.replaceAll("_", "-") === "--kv-transfer-config" ? "--kv-transfer-config" : arg);
      let transfer;
      try { transfer = primaryTransferConfig(kvOptionConfig({ args: out })); } catch { /* Report invalid JSON with the role below. */ }
      if (!transfer || typeof transfer !== "object" || Array.isArray(transfer)
          || typeof transfer.kv_connector !== "string" || !transfer.kv_connector.trim()) {
        throw new RangeError(`PD ${roleOverride}: --kv-transfer-config must contain a JSON object with a non-empty transfer kv_connector.`);
      }
    }
    if (instance) {
      const localHost = roleHost(roleOverride, instanceMeta, instanceMeta.currentNode);
      out = out.map((arg, i) => {
        // The transfer config is serialized below, after resolving its engine ID.
        if (out[i - 1] === "--kv-transfer-config") return arg;
        const localBind = out[i - 1] === "--host" || (typeof arg === "string" && arg.startsWith("--host="));
        return pdInstanceHostValue(arg, roleOverride, localBind ? localHost : instanceHead);
      });
    }
    if (poolProcess) verifyPoolProcessFlags(preset, roleOverride, poolProcess, parallelArgValues(out));
    if (!poolProcess && pdMeta && (pdMeta.structuredLaunch || assignedDevices || externalDp || nativePdPcp || preset?.roles?.[roleOverride]?.tp != null
          || pdRoleValue(recipe, roleOverride, "pp", hwProfile, hwProfileId) != null
          || pdRoleValue(recipe, roleOverride, "pcp", hwProfile, hwProfileId) != null)) {
      // A late CLI override must not invalidate the topology advertised to
      // the connector/router. Set topology through role fields, not raw args.
      const flags = parallelArgValues(out);
      const meta = pdMeta;
      const rankFlag = meta.structuredLaunch ? meta.structuredLaunch.rankFlag : meta.parallelism === "dep" ? depRankFlag(meta) : null;
      const expected = { "--tensor-parallel-size": meta.tp, "--pipeline-parallel-size": meta.pp };
      if (meta.structuredLaunch || assignedDevices || pdHasPcp || pdRoleValue(recipe, roleOverride, "pcp", hwProfile, hwProfileId) != null) {
        expected["--prefill-context-parallel-size"] = meta.pcp;
      }
      if (meta.parallelism === "dep") Object.assign(expected, {
        "--data-parallel-size": meta.dpSize, "--data-parallel-size-local": meta.dpLocal,
        ...(rankFlag && { [rankFlag]: meta.startRank }),
      });
      for (const [flag, size] of Object.entries(expected)) {
        const fallback = flag === "--pipeline-parallel-size" || flag === "--tensor-parallel-size" || flag === "--prefill-context-parallel-size" ? 1 : NaN;
        if (Number(flags.get(flag) ?? fallback) !== size) throw new RangeError(`PD ${roleOverride}: ${flag} conflicts with the role topology; set the parallel sizes in the role configuration.`);
      }
      const dep = meta.parallelism === "dep";
      const multiNode = meta.structuredLaunch?.mp ?? !dep;
      const wrongNodeLayout = Number(flags.get("--nnodes") ?? 1) !== (multiNode ? meta.nodes : 1)
        || Number(flags.get("--node-rank") ?? 0) !== (multiNode ? meta.currentNode : 0)
        || flags.has("--headless") !== (meta.structuredLaunch?.headless ?? (!dep && meta.currentNode > 0))
        || (!dep && (Number(flags.get("--data-parallel-size") ?? 1) !== 1 || Number(flags.get("--data-parallel-size-local") ?? 1) !== 1));
      const foreignRank = ["--data-parallel-rank", "--data-parallel-start-rank"].some((flag) => flag !== rankFlag && flags.has(flag));
      const expectedHost = roleHost(roleOverride, meta);
      const matchesHost = (flag) => flags.get(flag) === expectedHost || (instance && flags.get(flag) === "${" + expectedHost.slice(1) + "}");
      if (meta.structuredLaunch) {
        const { mp, loadBalanceFlag } = meta.structuredLaunch;
        if (wrongNodeLayout || dpRankFlags.some((flag) => flags.has(flag) !== (flag === rankFlag))
            || dpLbFlags.some((flag) => flags.has(flag) !== (flag === loadBalanceFlag))
            || (mp && (!matchesHost("--master-addr") || flags.get("--distributed-executor-backend") !== "mp"
              || flags.get("--data-parallel-backend") !== "mp"))
            || (dep && !matchesHost("--data-parallel-address"))) {
          throw new RangeError(`PD ${roleOverride}: launch flags conflict with the structured pool topology.`);
        }
      } else if (hasPdInstances) {
        const hostFlag = dep ? "--data-parallel-address" : "--master-addr";
        if (wrongNodeLayout || foreignRank || ((dep || meta.nodes > 1) && !matchesHost(hostFlag))) {
          throw new RangeError(`PD ${roleOverride}: launch flags conflict with the instance topology or its rendezvous address.`);
        }
      } else if (nativePdPcp) {
        const hybrid = dep && meta.nodes > 1;
        if (wrongNodeLayout || flags.has("--data-parallel-rank") || flags.has("--data-parallel-external-lb")
            || flags.has("--data-parallel-multi-port-external-lb")
            || flags.has("--data-parallel-hybrid-lb") !== hybrid
            || flags.has("--data-parallel-start-rank") !== hybrid) {
          throw new RangeError(`PD ${roleOverride}: native PCP launch flags conflict with the selected pool topology.`);
        }
      }
      if (!meta.structuredLaunch && assignedDevices) {
        const hybrid = dep && !externalDp && meta.nodes > 1;
        const externalModes = ["--data-parallel-external-lb", "--data-parallel-multi-port-external-lb"];
        if (wrongNodeLayout || foreignRank || flags.has("--data-parallel-hybrid-lb") !== hybrid
            || ((!dep || !externalDp) && externalModes.some((flag) => flags.has(flag)))) {
          throw new RangeError(`PD ${roleOverride}: launch flags conflict with the ${sharedNode ? "shared_node" : "selected device"} pool topology.`);
        }
      }
      if (!meta.structuredLaunch && externalDp && meta.parallelism === "dep") {
        const singleEndpoint = meta.dpSize === 1 || meta.internalDp;
        const selected = singleEndpoint ? null
          : meta.dpLocal > 1 ? "--data-parallel-multi-port-external-lb" : "--data-parallel-external-lb";
        const modes = ["--data-parallel-hybrid-lb", "--data-parallel-multi-port-external-lb", "--data-parallel-external-lb"];
        const conflictingRank = ["--data-parallel-rank", "--data-parallel-start-rank"]
          .some((flag) => flags.has(flag) && (singleEndpoint || (ascendPdPcp && flag !== rankFlag)));
        if ((selected && !flags.has(selected)) || modes.some((flag) => flag !== selected && flags.has(flag)) || conflictingRank) {
          throw new RangeError(`PD ${roleOverride}: rank or load-balancing flags conflict with the selected DP mode.`);
        }
      }
    }
    const layout = instanceTopology ?? pdMeta?.instanceTopology;
    if (layout && out.includes("--device-ids")) {
      const ids = out[out.lastIndexOf("--device-ids") + 1];
      validateInstanceDeviceIds(ids, buildEnv(roleOverride, pick), hwProfile.brand, gpuCount, layout,
        pdMeta?.devices, roleOverride ? `PD ${roleOverride}` : "Instance topology");
    }
    // Catalog connector placeholders use the same pool topology as the launch
    // commands. Replace whole JSON values before serializing to keep sizes numeric.
    if (roleOverride && strategy.deploy_type === "pd_cluster") {
      const sizes = Object.fromEntries(["prefill", "decode"].flatMap((role) => {
        const meta = roleMeta(role);
        return [[`{${role}_dp_size}`, meta.dpSize], [`{${role}_tp_size}`, meta.tp], [`{${role}_pp_size}`, meta.pp]];
      }));
      const expand = (value) => typeof value === "string" ? sizes[value] ?? value
        : Array.isArray(value) ? value.map(expand)
        : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(([key, val]) => [key, expand(val)])) : value;
      out = out.map((token, i) => out[i - 1] === "--kv-transfer-config" && /\{(?:prefill|decode)_(?:dp|tp|pp)_size\}/.test(token)
        ? JSON.stringify(expand(JSON.parse(token))) : token);
    }
    // The existing {port} substitution stays string-valued (e.g. MoRI-IO).
    if (out.some((t) => typeof t === "string" && t.includes("{port}"))) {
      const port = String(servedPort(out));
      out = out.map((t) => (typeof t === "string" ? t.replaceAll("{port}", port) : t));
    }
    if (sharedNode) out = out.map(sharedHost);
    if (instance) {
      const cfgIndex = out.lastIndexOf("--kv-transfer-config") + 1;
      const config = rawTransferConfigOf(out);
      setPdInstanceEngineId(config, roleOverride, instanceMeta);
      out = [...out];
      out[cfgIndex] = JSON.stringify(config, (key, value) =>
        key === "engine_id" ? value : pdInstanceHostValue(value, roleOverride, instanceHead));
    }
    return dynamo ? dynamoParserArgs(dedupeArgs(out), dynamo, parserWarnings) : out;
  }

  // Helper to merge env
  function buildEnv(roleOverride, pick) {
    const pool = roleOverride && strategy.deploy_type === "pd_cluster" ? roleMeta(roleOverride, pick) : null;
    const spansNodes = pool ? pool.nodes > 1 : strategy.deploy_type === "multi_node" && nodeCount > 1;
    const env = spansNodes ? { ...hwProfile.multi_node_env } : {};
    Object.assign(env, recipe.model?.base_env);
    applyEnvLayer(env, variant, "extra_env");
    // Keep the existing precedence for assignments. Exact hardware removals
    // also cover generic strategy, PD role and generation defaults below.
    Object.assign(env, variantHardwareOverride?.extra_env);

    // Strategy env
    if (strategy.deploy_type !== "pd_cluster") {
      applyEnvLayer(env, strategy);
    } else if (roleOverride) {
      removeEnvKeys(env, strategy.remove_env);
      applyEnvLayer(env, strategy[roleOverride]);
      Object.assign(env, pdConnector?.[roleOverride]?.env || {});
    }
    if (dynamo && roleOverride) applyEnvLayer(env, dynamo);
    // Composing-option env, after the strategy's so the option wins (under
    // PD only on the roles it joins).
    if (kvOpt?.env && (strategy.deploy_type !== "pd_cluster" || kvOpt.pd?.roles?.includes(roleOverride))) {
      Object.assign(env, kvOpt.env);
    }
    // Mooncake composition: instances (any serving strategy) and PD roles
    // read the shared config via MOONCAKE_CONFIG_PATH (+ PYTHONHASHSEED for
    // consistent prefix hashing across processes).
    if (kvComposing) {
      Object.assign(env, kvStoreStrat.vllm?.env || {});
    } else if (strategy.deploy_type === "pd_cluster" && roleOverride
        && kvStoreStrat?.pd) {
      Object.assign(env, kvStoreStrat.vllm?.env || {});
    }

    // Default visibility on dedicated nodes and in the legacy co-located
    // layout. Explicit masks are applied after the final env layer.
    if (pool && !sharedNode && !poolLaunch) {
      const { nodes: rolePoolNodes, devices } = pool;
      if (rolePoolNodes >= 1) {
        if (!devices) {
          const visible = Array.from({ length: gpuCount }, (_, i) => i).join(",");
          if (hwProfile.brand === "Huawei") {
            // Ascend PCP normally inherits the host's ordered mask.
            if (!ascendPdPcp) env.ASCEND_RT_VISIBLE_DEVICES ??= visible;
          } else env.CUDA_VISIBLE_DEVICES = visible;
        }
        // Cross-node NCCL/GLOO for this role only kicks in when the role
        // spans 2+ nodes. Single-node roles use NIXL for cross-role transfer
        // and don't need socket-iface hints.
        if (rolePoolNodes >= 2) {
          env.GLOO_SOCKET_IFNAME = "$IFACE_NAME";
          env.NCCL_SOCKET_IFNAME = "$IFACE_NAME";
        }
      } else {
        // Co-located demo: first half for prefill, second half for decode.
        const half = Math.floor(gpuCount / 2);
        if (half > 0) {
          const ids = roleOverride === "prefill"
            ? Array.from({ length: half }, (_, i) => i)
            : Array.from({ length: gpuCount - half }, (_, i) => half + i);
          env[hwProfile.brand === "Huawei" ? "ASCEND_RT_VISIBLE_DEVICES" : "CUDA_VISIBLE_DEVICES"] = ids.join(",");
        }
      }
    }

    // Strategy overrides env
    const so = recipe.strategy_overrides?.[strategyName];
    if (roleOverride) {
      applyEnvLayer(env, so);
      applyEnvLayer(env, so?.[roleOverride]);
    } else {
      Object.assign(env, so?.env);
      applyEnvLayer(env, so, "extra_env");
    }

    // Hardware overrides env — same three-layer precedence as the args block:
    // a per-strategy generation override REPLACES both recipe and variant;
    // otherwise the recipe baseline applies to every variant and the variant's
    // own generation block layers on top additively (applies to `default` too).
    // An exact-GPU strategy delta is then applied last.
    const envRecipeHo = hardwareOverrideEntries(recipe.hardware_overrides, hwProfile, hwProfileId);
    const envStrategyHo = hardwareOverrideEntries(so?.hardware_overrides, hwProfile, hwProfileId);
    const familyEnv = envStrategyHo.general
      ? { ...(envStrategyHo.general.extra_env || {}) }
      : {
        ...(envRecipeHo.general?.extra_env || {}),
        ...(hardwareOverrideEntries(variant?.hardware_overrides, hwProfile, hwProfileId).general?.extra_env || {}),
      };
    Object.assign(env, familyEnv);
    applyEnvLayer(env, envRecipeHo.exact, "extra_env");
    // Restore a variant's exact value if a broader removal cleared it, or
    // if a family assignment shadowed it. Recipe-exact assignments still win.
    for (const [key, value] of Object.entries(variantHardwareOverride?.extra_env || {})) {
      const familySetKey = Object.hasOwn(familyEnv, key);
      if (!Object.hasOwn(env, key) || (familySetKey && !Object.hasOwn(envRecipeHo.exact?.extra_env || {}, key))) {
        env[key] = value;
      }
    }
    removeEnvKeys(env, variantHardwareOverride?.remove_env);
    applyEnvLayer(env, envStrategyHo.exact, "extra_env");
    const envRoleExactHo = roleOverride
      ? so?.[roleOverride]?.hardware_overrides?.[hwProfileId]
      : null;
    applyEnvLayer(env, envRoleExactHo, "extra_env");

    // Feature env — the mirror of the feature args block in buildArgs (step 7),
    // applied after every override layer so an enabled feature wins, and gated
    // identically (strategy allowlist, Mooncake-companion skip, active mode) so
    // a feature's env and args can never disagree about whether it's on.
    // Needed by features whose documented launch line is env + flags rather
    // than flags alone, e.g. long_context's VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.
    for (const f of enabledFeatures || []) {
      const feat = recipe.features?.[f];
      if (!feat) continue;
      if (!isFeatureAllowedForStrategy(feat, strategyName)) continue;
      if (!isFeatureSupportedOnHardware(feat, hwProfile, hwProfileId)) continue;
      if (kvComposing && feat.companion?.command) continue;
      if (feat.modes && typeof feat.modes === "object") {
        const modeKey = resolveModeKey(feat, f, variant, variantKey, hwProfile, hwProfileId, featureModes?.[f]);
        const mode = modeKey ? feat.modes[modeKey] : null;
        if (mode) {
          const modeHo = hardwareKeyedValue(mode.hardware_overrides, hwProfile, hwProfileId);
          const modeEnv = modeHo?.env ?? mode.env;
          if (modeEnv) Object.assign(env, modeEnv);
        }
        continue;
      }
      const featHo = hardwareKeyedValue(feat.hardware_overrides, hwProfile, hwProfileId);
      const featEnv = featHo?.env ?? feat.env;
      if (featEnv) Object.assign(env, featEnv);
    }

    if (pool?.instanceCount) applyEnvLayer(env, preset.roles[roleOverride].instances[pool.currentInstance]);

    // NVL4-only env vars are meaningful only on GB200/GB300/VR200 trays. Drop them
    // for any other hardware regardless of where they came from (strategy YAML
    // or recipe-level pd_cluster override).
    if (strategy.deploy_type === "pd_cluster" && !NVL4_HW_IDS.has(hwProfileId)) {
      for (const key of NVL4_ONLY_ENV_KEYS) delete env[key];
    }
    if (strategy.deploy_type === "pd_cluster" && hwProfile.brand === "Huawei") {
      for (const key of Object.keys(env)) if (/^(CUDA_|NCCL_|UCX_)/.test(key)) delete env[key];
    }

    // Bind NICs to the physical node and rendezvous with this instance's
    // head. Legacy DEP recipes use the role's first-host placeholder for
    // per-node side channels; TP followers only need their local NICs.
    if (pool && !poolLaunch) {
      const originalHead = `$${roleOverride.toUpperCase()}_NODE_1`;
      const mode = hasPdInstances ? pool.parallelism : pdNodes?.[roleOverride]?.parallelism ||
        pdRoleParallelism(recipe, strategy, roleOverride, hwProfile, hwProfileId);
      for (const key of Object.keys(env)) {
        if (!pool.instanceCount && env[key] !== originalHead) continue;
        const localBind = key === "HCCL_IF_IP" || key === "VLLM_HOST_IP" || (pool.instanceCount && key === "VLLM_NIXL_SIDE_CHANNEL_HOST");
        const bindToNode = localBind || (mode === "dep" && !(hasPdInstances && key === "MASTER_ADDR"));
        const host = pdNodeHost(roleOverride, pool, bindToNode ? pool.currentNode : 0);
        env[key] = pool.instanceCount ? pdInstanceHostValue(env[key], roleOverride, host) : host;
      }
    }

    if (smgGrpc || ascend || singlePool) {
      // gRPC and the qualified Ascend pool launches use the Python frontend.
      env.VLLM_USE_RUST_FRONTEND = "0";
    } else {
      Object.assign(env, taxonomy.frontends?.[resolveFrontend(recipe, frontend, taxonomy, variant)]?.env);
    }
    // An explicit hub is authoritative even if an older recipe sets the env.
    Object.assign(env, hub?.env);
    if (instanceTopology) validateInstanceDeviceMask(env, hwProfile.brand, instanceTopology.devicesPerNodeUsed);
    if (roleOverride && (sharedNode || preset?.roles?.[roleOverride]?.devices !== undefined)) {
      const mask = hwProfile.brand === "Huawei" ? "ASCEND_RT_VISIBLE_DEVICES" : "CUDA_VISIBLE_DEVICES";
      const ids = pool.devices.join(",");
      const maskKeys = hwProfile.brand === "AMD" ? [mask, "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"] : [mask];
      for (const key of maskKeys) {
        if (env[key] != null && String(env[key]) !== ids) {
          throw new RangeError(`PD ${roleOverride}: ${key} conflicts with the ${sharedNode ? "shared_node" : "declared"} device mask ${ids}.`);
        }
      }
      env[mask] = ids;
      if (sharedNode) {
        for (const key of Object.keys(env)) env[key] = sharedHost(env[key]);
      }
    }
    const pdTopology = pool?.instanceTopology;
    if (pdTopology) validateInstanceDeviceMask(env, hwProfile.brand, pdTopology.devicesPerNodeUsed, `PD ${roleOverride}`);
    return env;
  }

  // Dynamo workers launch via `python3 -m dynamo.vllm --model <id>`; every
  // other path is `vllm serve <id>`.
  const serveHead = dynamo
    ? `${dynamo.launcher || "python3 -m dynamo.vllm"} --model ${modelId}`
    : `vllm serve ${modelId}`;
  function finalServeArgs(args) {
    const tokens = args.filter(Boolean);
    if (!tokens.includes("--headless")) return dedupeArgs(tokens);
    // --headless already selects zero API processes. Drop explicit counts,
    // including aliases and --flag=value forms, after all role/transport edits.
    const kept = [];
    for (let i = 0; i < tokens.length; i++) {
      const arg = tokens[i];
      if (!/^(?:--api[-_]server[-_]count|-asc)(?:=|$)/.test(arg)) {
        kept.push(arg);
        continue;
      }
      const value = tokens[i + 1];
      if (!arg.includes("=") && value !== undefined && (!value.startsWith("-") || /^-\d+$/.test(value))) i++;
    }
    return dedupeArgs(kept);
  }
  function formatCommand(args) {
    const filtered = finalServeArgs(args);
    if (filtered.length === 0) return serveHead;
    // Pair each --flag with its immediate value on the same line so the output
    // reads like the human-written command in the recipe guide, not
    // --flag\n value\n --flag\n value\n ...
    const lines = [];
    for (let i = 0; i < filtered.length; i++) {
      const cur = filtered[i];
      const next = filtered[i + 1];
      if (cur.startsWith("-") && next !== undefined && !next.startsWith("-")) {
        lines.push(`${cur} ${shellQuote(next)}`);
        i++;
      } else {
        lines.push(cur);
      }
    }
    return `${serveHead} \\\n  ${lines.join(" \\\n  ")}`;
  }

  // Companion to formatCommand: returns the deduped flat argv (no shell
  // quoting, no line continuations) so JSON consumers can spawn vllm without
  // going through a shell. ["vllm", "serve", "<model>", ...flags].
  function formatArgv(args) {
    const filtered = finalServeArgs(args);
    const head = dynamo
      ? [...(dynamo.launcher || "python3 -m dynamo.vllm").split(/\s+/), "--model", modelId]
      : ["vllm", "serve", modelId];
    return [...head, ...filtered];
  }

  const deployType = strategy.deploy_type || "single_node";

  if (poolLaunch) {
    if (!ascend || pdConnectorSel !== "mooncake_ascend")
      throw new RangeError("pd_launch requires Ascend PD and the Mooncake transfer connector");
    if (dcpSize != null && dcpSize !== poolRoleMeta(preset, "decode").dcp)
      throw new RangeError("pd_launch: DCP conflicts with the fixed decode role");
    return renderAscendPoolLaunch({ preset, pdNodes, poolInputs, architecture: recipe.model?.architecture, proxy: ascend, motor, selectedConnector: pdConnectorSel,
      build: (role, poolProcess) => ({ argv: formatArgv(buildArgsRaw(role, null, 0, { poolProcess })), env: { ...buildEnv(role), ...poolProcess.env } }),
    });
  }
  if (deployType === "pd_cluster") {
    const pMeta = roleMeta("prefill");
    const dMeta = roleMeta("decode");
    const structuredPd = !!(pMeta.instanceTopology || dMeta.instanceTopology);
    if (hasDeviceList && pMeta.poolGpus + dMeta.poolGpus < minGpusForStrategy(recipe, strategyName, hwProfileId)) {
      throw new RangeError(`PD: the ${pMeta.poolGpus + dMeta.poolGpus} selected devices are below the pd_cluster strategy minimum.`);
    }
    // A recipe or preset layer may write a role's whole --kv-transfer-config
    // (MiniMax-M3.1-Flash on MI355X composes NIXL with CPU offload by hand).
    // Ascend routes HTTP endpoints independently of the connector implementation.
    // Other routers pin a transfer protocol: a different connector pick can't
    // apply: render the default, with the reason, rather than a
    // router whose KV mode disagrees with its workers.
    if (!nativePdPcp && pdConnectorPick && pdConnectorSel === pdConnectorPick && !dynamo && !ascend) {
      const clash = ["prefill", "decode"].find((role) => {
        const name = pdConnector[role]?.config?.kv_connector;
        return name && transferConnectorOf(dedupeArgs(buildArgs(role, null).filter(Boolean))) !== name;
      });
      if (clash) {
        const again = [...arguments];
        again[18] = null;
        const result = resolveCommandImpl(...again);
        if (result?.kvConnector) {
          result.kvConnector.unavailableReason = `This recipe's ${clash} command on ${hwProfile.display_name || hwProfileId} sets its own --kv-transfer-config, so ${pdConnector.display_name || pdConnectorPick} can't replace it.`;
        }
        return result;
      }
    }
    const policy = strategy.router?.policy || "round_robin";
    const rawPrefillArgs = buildArgs("prefill", null);
    const rawDecodeArgs = buildArgs("decode", null);
    let layouts;
    if (pMeta.structuredLaunch || dMeta.structuredLaunch) {
      const topology = (role, meta, args) => {
        const dcp = Number(parallelArgValues(args).get("--decode-context-parallel-size") ?? 1);
        if (!supportsDcpSize(meta, dcp)) {
          throw new RangeError(`PD ${role}: DCP ${dcp} is incompatible with TP ${meta.tp} and PCP ${meta.pcp}.`);
        }
        return { dp_size: meta.dpSize, pp_size: meta.pp, tp_size: meta.tp, pcp_size: meta.pcp, dcp_size: dcp };
      };
      layouts = { prefill: topology("prefill", pMeta, rawPrefillArgs), decode: topology("decode", dMeta, rawDecodeArgs) };
    }
    // Each independent service has its own flags and engine ID, but shares the role's layout.
    const finalizePdArgs = (role, args) => ascend && layouts ? withMooncakeTopology(args, layouts, role, dcpSize != null) : args;
    const pdInstanceArgs = (role, pick) => finalizePdArgs(role, buildArgs(role, null, 1, pick));
    let prefillArgs = finalizePdArgs("prefill", rawPrefillArgs);
    let decodeArgs = finalizePdArgs("decode", rawDecodeArgs);
    if (nativePdPcp) validateNixlPcp(prefillArgs, decodeArgs, pMeta, dMeta);
    if (ascendPdPcp) validateAscendPcp(prefillArgs, decodeArgs, pMeta, dMeta);
    const workerPort = (role, args, fallback) => {
      if (!structuredPd && !nativePdPcp && !sharedNode && !hasDeviceList) return fallback;
      const portValue = structuredPd ? parallelArgValues(args).get("--port") : lastFlagValue(args, "--port");
      const port = Number(portValue ?? (args.includes("--port") ? NaN : 8000));
      if (!Number.isInteger(port) || port < 1 || port > 65535) throw new RangeError(`PD ${role}: invalid HTTP port.`);
      return port;
    };
    const prefillPort = workerPort("prefill", prefillArgs, 8001);
    const decodePort = workerPort("decode", decodeArgs, 8002);
    const localEndpoints = (meta) => (meta.structuredLaunch ? meta.structuredLaunch.external
      : !meta.internalDp && externalDp && meta.parallelism === "dep") ? meta.dpLocal : 1;
    const endpoints = (role, meta, port, local) => {
      if (!Number.isInteger(port) || port < 1 || port + local - 1 > 65535) {
        throw new RangeError(`PD ${role}: HTTP ports must fit in 1..65535.`);
      }
      const span = meta.instanceTopology?.nodesPerReplica ?? 1;
      const servingNodes = meta.structuredLaunch ? (meta.structuredLaunch.external ? meta.nodes / span : 1)
        : meta.parallelism === "dep" ? Math.max(1, meta.nodes) : 1;
      return Array.from({ length: servingNodes }, (_, node) =>
        Array.from({ length: local }, (_, rank) => ({ host: roleHost(role, meta, node * span), port: port + rank }))).flat();
    };
    const routerEndpoints = (role, meta, port) => endpoints(role, meta, port, meta.structuredLaunch ? localEndpoints(meta) : 1)
      .map(({ host, port }) => `    --${role} http://${host}:${port} \\`);
    const prefillEndpoints = routerEndpoints("prefill", pMeta, prefillPort);
    const decodeEndpoints = routerEndpoints("decode", dMeta, decodePort);
    // intra-node-data-parallel-size = max dp_local across the two pools for
    // DEP setups; 1 for pure-TP PD. Recipes can pin it via
    // strategy_overrides.<strategy>.router.intra_node_data_parallel_size.
    const intraDp = recipe.strategy_overrides?.[strategyName]?.router?.intra_node_data_parallel_size
      ?? Math.max(pMeta.structuredLaunch ? 1 : pMeta.dpLocal, dMeta.structuredLaunch ? 1 : dMeta.dpLocal, 1);
    // Router --host / --port use the same $ROUTER_HOST / $ROUTER_PORT vars
    // that curl / bench target, so filling them once in the Endpoints panel
    // makes the router and clients agree. Unfilled, shell leaves the $VAR
    // literal — vllm-router won't accept that, so the user must either fill
    // the panel or `export ROUTER_HOST=…; export ROUTER_PORT=…` first.
    // The connector sets the router's KV mode: NIXL (the default) takes the
    // static endpoints, Mooncake adds each prefill's bootstrap port, and
    // MoRI-IO workers register through discovery instead of being listed.
    const rc = pdConnector?.router || {};
    const bootstrap = rc.bootstrap_port ? ` ${rc.bootstrap_port}` : "";
    const routerLines = [
      `vllm-router --policy ${policy} \\`,
      `    --vllm-pd-disaggregation \\`,
      ...(rc.kv_connector && rc.kv_connector !== "nixl" ? [`    --kv-connector ${rc.kv_connector} \\`] : []),
      ...(rc.discovery_port
        ? [`    --vllm-discovery-address 0.0.0.0:${rc.discovery_port} \\`]
        : [...prefillEndpoints.map((l) => l.replace(/ \\$/, `${bootstrap} \\`)), ...decodeEndpoints]),
      `    --host $ROUTER_HOST \\`,
      `    --port $ROUTER_PORT \\`,
      `    --intra-node-data-parallel-size ${intraDp}`,
    ];
    const routerCommand = routerLines.join("\n");

    const smgWorkers = [];
    if (smg) {
      for (const [role, args, kvRole] of [["prefill", prefillArgs, "kv_producer"], ["decode", decodeArgs, "kv_consumer"]]) {
        const finalArgs = dedupeArgs(args.filter(Boolean));
        const value = (flag) => {
          const index = finalArgs.indexOf(flag);
          return index !== -1 ? finalArgs[index + 1] : undefined;
        };
        let kv;
        try { kv = JSON.parse(value("--kv-transfer-config")); } catch { /* Report unsupported config below. */ }
        const port = value("--port");
        if (kv?.kv_connector !== "NixlConnector" || kv?.kv_role !== kvRole || !/^\d+$/.test(port)) {
          routerUnavailableReason = "SMG requires NixlConnector producer/consumer workers with numeric ports. Remove incompatible worker overrides.";
          smg = null;
          smgGrpc = false;
          break;
        }
        smgWorkers.push({ role, port, kvRole });
      }
    }
    const grpcConfig = recipe.model?.smg_grpc;
    if (smgGrpc) {
      // Keep engine/KV flags; the gateway now owns chat rendering and parsing.
      const grpcArgs = (args) => [
        ...stripArgs(args, ["--tool-call-parser", "--reasoning-parser", "--enable-auto-tool-choice",
          "--default-chat-template-kwargs"]),
        // vLLM dispatches gRPC before headless; followers must not start an API server.
        ...(args.includes("--headless") ? [] : ["--grpc", "--host", "0.0.0.0"]),
      ];
      prefillArgs = grpcArgs(prefillArgs);
      decodeArgs = grpcArgs(decodeArgs);
    }
    const smgRouterArgs = smg ? [
      "--pd-disaggregation",
      `--policy ${smg.policy || "round_robin"}`,
      ...(smgGrpc ? [
        ...smgWorkers.map(({ role, port }) => `--${role} grpc://${roleHost(role)}:${port}`),
        `--model-path ${shellQuote(modelId)}`,
        `--reasoning-parser ${enabledFeatures.includes("reasoning") ? grpcConfig.reasoning_parser : "passthrough"}`,
        `--tool-call-parser ${enabledFeatures.includes("tool_calling") ? grpcConfig.tool_call_parser : "passthrough"}`,
      ] : []),
      "--host 0.0.0.0", "--port $ROUTER_PORT",
    ].join(" \\\n    ") : "";
    const smgReplicaComments = smgGrpc ? [
      "# Multiple prefill replicas: --prefill grpc://prefill-a:8001 --prefill grpc://prefill-b:8001",
      "# Multiple decode replicas: --decode grpc://decode-a:8002 --decode grpc://decode-b:8002",
      "# Repeat each flag (no commas); use serving heads, not headless TP/TEP followers.",
      "",
    ].join("\n") : "";
    const registration = smg && !smgGrpc ? {
      label: "Register workers",
      description: "After both workers and SMG are running, register the NIXL roles, then wait for readiness before sending requests.",
      command: [
        "set -e",
        ...smgWorkers.map(({ role, port, kvRole }) => [
          'curl --fail-with-body -sS -X POST "http://$ROUTER_HOST:$ROUTER_PORT/workers" \\',
          '  -H "Content-Type: application/json" --data-binary @- <<JSON',
          JSON.stringify({ url: `http://${roleHost(role)}:${port}`, worker_type: role, runtime_type: "vllm", kv_connector: "NixlConnector", kv_role: kvRole }),
          "JSON",
        ].join("\n")),
        'curl --fail --retry 60 --retry-delay 2 --retry-all-errors --max-time 5 "http://$ROUTER_HOST:$ROUTER_PORT/readiness"',
      ].join("\n\n"),
    } : null;
    // Mooncake composed into PD: surface master / store / config so the PD
    // block can render their tabs and the per-node config heredoc.
    const pdMooncake = (kvStoreStrat?.pd)
      ? {
          master: {
            command: kvStoreStrat.mooncake_master?.command || "mooncake_master",
            description: kvStoreStrat.mooncake_master?.description || "",
          },
          store: kvStoreStrat.mooncake_store_config ? {
            command: kvStoreStrat.mooncake_store_config.command,
            description: kvStoreStrat.mooncake_store_config?.description || "",
            config: kvStoreStrat.mooncake_store_config?.config || null,
            note: kvStoreStrat.mooncake_store_config?.note || "",
          } : null,
          config: kvStoreStrat.mooncake_vllm_config?.template || {},
          configNote: kvStoreStrat.mooncake_vllm_config?.note || "",
          install: resolveBrandInstall(kvStoreStrat.vllm?.install),
        }
      : null;
    let ascendRouter;
    if (ascend) {
      const engineIds = new Map();
      let transferConnector;
      let layerwise = false;
      const instanceEndpoints = (role, meta, args) => {
        const final = dedupeArgs(args);
        if (motor) layerwise ||= motorLayerwise(rawTransferConfigOf(final));
        const fallback = (ascendPdPcp || hasPdInstances) && final.includes("--port") ? NaN : 8000;
        const port = structuredPd ? workerPort(role, final, 8000) : Number(lastFlagValue(final, "--port") ?? fallback);
        if (hasPdInstances) {
          const name = recordPdInstanceTransfer(rawTransferConfigOf(final), role, meta, { prefill: pMeta, decode: dMeta }, engineIds);
          if (transferConnector && name !== transferConnector) {
            throw new RangeError(`PD ${role}: instances must use matching transfer connectors (${transferConnector} and ${name}).`);
          }
          transferConnector = name;
        }
        return endpoints(role, meta, port, localEndpoints(meta));
      };
      const instanceGroups = (role, meta, args) => {
        if (!meta.instanceCount) return [instanceEndpoints(role, meta, args)];
        return preset.roles[role].instances.map((_, instance) => {
          if (instance === meta.currentInstance) return instanceEndpoints(role, meta, args);
          const pick = { instance, rank: 0 };
          return instanceEndpoints(role, roleMeta(role, pick), pdInstanceArgs(role, pick));
        });
      };
      const prefill = instanceGroups("prefill", pMeta, prefillArgs);
      const decode = instanceGroups("decode", dMeta, decodeArgs);
      const image = isDockerEnabled(recipe, variant, hwProfile)
        && computeDockerMeta(recipe, variant, hwProfile, hwProfileId, taxonomy, motor ? presetImage(preset.image)?.vllm : undefined).image;
      if (motor) {
        const ports = coordinatorPorts(preset);
        const host = directCoordinatorBind(preset, layerwise, { prefill: pMeta, decode: dMeta });
        for (const group of [...prefill, ...decode]) {
          if (group.some((ep) => ep.host === host && (ports.includes(ep.port) || ep.port === (preset.router_port ?? 30000))))
            throw new RangeError("coordinator.bind conflicts with a worker port on " + host);
        }
        ascendRouter = buildMotorRouter({ motor, prefill, decode, layerwise, image, host,
          port: "$ROUTER_PORT", coordinator: preset.coordinator });
      } else {
        const pEndpoints = prefill.flat();
        const dEndpoints = decode.flat();
        const argv = ["python", ascend.script, "--host", "0.0.0.0", "--port", "$ROUTER_PORT",
          "--prefiller-hosts", ...pEndpoints.map((ep) => ep.host), "--prefiller-ports", ...pEndpoints.map((ep) => String(ep.port)),
          "--decoder-hosts", ...dEndpoints.map((ep) => ep.host), "--decoder-ports", ...dEndpoints.map((ep) => String(ep.port))];
        const proxyArgs = argv.slice(1).map(shellQuote).join(" ");
        ascendRouter = { label: ascend.display_name, command: `python ${proxyArgs}`, argv,
          ...(image && { dockerCommand: `docker run --rm --network host --entrypoint python ${shellQuote(image)} ${proxyArgs}` }) };
      }
    }
    const prefillEnv = buildEnv("prefill");
    const decodeEnv = buildEnv("decode");
    if (sharedNode) {
      const bindings = [];
      const reserve = (label, start, count) => {
        const end = start + count - 1;
        if (!Number.isInteger(start) || start < 1 || end > 65535) {
          throw new RangeError(`PD shared_node: ${label} ports must fit in 1..65535.`);
        }
        const other = bindings.find((entry) => entry.start <= end && start <= entry.end);
        if (other) {
          const fix = label === "decode HTTP" ? "Set roles.decode.args --port to a disjoint range." : "Set distinct ports for the two listeners.";
          throw new RangeError(`PD shared_node: ${other.label} ports ${other.start}–${other.end} and ${label} ports ${start}–${end} overlap. ${fix}`);
        }
        bindings.push({ label, start, end });
      };
      // Dynamo workers register over their request plane; they have no HTTP listener.
      if (!dynamo) {
        reserve("prefill HTTP", prefillPort, localEndpoints(pMeta));
        reserve("decode HTTP", decodePort, localEndpoints(dMeta));
      }
      for (const [role, meta, args, env] of [
        ["prefill", pMeta, prefillArgs, prefillEnv], ["decode", dMeta, decodeArgs, decodeEnv],
      ]) {
        reserveTransferPorts(rawTransferConfigOf(args), role, meta, env, reserve);
        const rpc = lastFlagValue(args, "--data-parallel-rpc-port");
        if (meta.parallelism === "dep" && rpc != null) {
          reserve(`${role} DP RPC`, Number(rpc), 1);
        }
      }
    }
    const workerDocker = ascend ? { ...pdConnector?.docker, ...ascend.docker } : pdConnector?.docker || null;
    // Dedicated Ascend PCP inherits the host's mask. A shared worker receives its own half.
    if (ascendPdPcp && !sharedNode) workerDocker.flags = [...(workerDocker.flags || []), "--env=ASCEND_RT_VISIBLE_DEVICES"];
    return {
      deployType,
      nodeCount,
      ...(sharedNode && { sharedNode }),
      ...(pdMooncake ? { mooncake: pdMooncake } : {}),
      prefill: {
        command: formatCommand(prefillArgs),
        argv: formatArgv(prefillArgs),
        env: prefillEnv,
        ...pMeta,
      },
      decode: {
        command: formatCommand(decodeArgs),
        argv: formatArgv(decodeArgs),
        env: decodeEnv,
        ...dMeta,
      },
      ...(hasPdInstances && {
        // JSON/Markdown enumerate instances and their ranks without rebuilding
        // the router (and every other instance) for each node.
        pdNodeCommand(role, instance, rank) {
          const pick = { instance, rank };
          const args = pdInstanceArgs(role, pick);
          return { ...roleMeta(role, pick), command: formatCommand(args), argv: formatArgv(args), env: buildEnv(role, pick) };
        },
      }),
      orchestrator: dynamo ? "dynamo" : smg ? "smg" : motor ? "motor" : ascend ? "ascend-proxy" : "vllm-router",
      pdRouter: dynamo ? "dynamo" : smg ? "smg" : motor ? "motor" : ascend ? "ascend" : "vllm",
      ...(ascend ? { frontendRequired: "python" } : {}),
      ...(smg ? { transport: smgGrpc ? "grpc" : "http" } : {}),
      ...(smgGrpc ? {
        workerInstall: `uv pip install ${smg.grpc.packages}`,
        workerDockerSetup: `python3 -m pip install --no-cache-dir ${smg.grpc.packages}`,
      } : {}),
      ...(routerUnavailableReason ? { routerUnavailableReason } : {}),
      ...(parserWarnings.size ? { parserWarnings: [...parserWarnings] } : {}),
      ...(presetWarnings.size ? { presetWarnings: [...presetWarnings] } : {}),
      ...(registration ? { registration } : {}),
      router: dynamo
        ? {
            label: dynamo.frontend?.label || "Frontend",
            command: [
              `python3 -m dynamo.frontend \\`,
              `    --http-port $ROUTER_PORT \\`,
              `    --router-mode ${dynamo.frontend?.router_mode || "round-robin"}`,
            ].join("\n"),
            env: applyEnvLayer({}, dynamo),
            install: dynamoInstallSteps(dynamo)[0]?.command,
          }
        : smg ? {
            label: "SMG",
            command: `${smgReplicaComments}smg launch \\\n    ${smgRouterArgs}`,
            install: smg.install,
            ...(isDockerEnabled(recipe, variant, hwProfile) && {
              dockerCommand: `${smgReplicaComments}docker run --rm --network host \\\n    ${smgGrpc ? "-v ~/.cache/huggingface:/root/.cache/huggingface \\\n    " : ""}${smg.docker_image} \\\n    ${smgRouterArgs}`,
              dockerInstall: `docker pull ${smg.docker_image}`,
            }),
          } : ascendRouter || {
            command: routerCommand,
            install: "uv pip install vllm-router",
          },
      ...(dynamo?.infra ? {
        infra: {
          label: dynamo.infra.label || "Control plane",
          description: dynamo.infra.description || "",
          command: String(dynamo.infra.command).trimEnd(),
        },
      } : {}),
      ...(dynamo ? { dynamoInstall: dynamoInstallSteps(dynamo) } : {}),
      kvConnector: pdConnectorSel ? {
        selected: pdConnectorSel,
        unavailableReason: pdConnectorUnavailable,
        install: dynamoInstallSteps({ install: resolveBrandInstall(pdConnector?.install) }),
        // NIXL advertises the node IP. Structured workers can also bind DP
        // listeners and multiple HTTP ports, which need the host network.
        docker: nativePdPcp || sharedNode || structuredPd
          ? { ...workerDocker, host_network: true } : workerDocker,
      } : null,
      routerConfig: strategy.router || { policy: "round_robin" },
    };
  }

  if (kvComposing) {
    // Mooncake deployment shell around the serving strategy: vllm-router
    // (cache-aware, 2+ instances) + mooncake_master + (optionally)
    // mooncake_store_service + N × vLLM instances + a shared config JSON.
    // Each instance's command was built ABOVE by the selected serving
    // strategy (TP/TEP/DEP, single- or multi-node) with the
    // MooncakeStoreConnector args/env appended — the KV layer never decides
    // parallelism.
    //
    // Two orthogonal axes (mirrors agentx's `count` × `nodes_per_instance`):
    //   instances — how many independent vLLM engines sit behind the router
    //               (kvInstances param → kv YAML default_instances → 2).
    //   nodeCount — nodes PER INSTANCE, straight from the Nodes row. 1 =
    //               single-node engine; >1 = each instance shards across
    //               nodes via the serving strategy's own mp-backend args.
    // The router lists one endpoint per instance (each instance's head node).
    const instances = kvInstanceCount;
    const multiNodeInstance = strategy.deploy_type === "multi_node" && nodeCount > 1;
    const vllmArgs = multiNodeInstance ? buildArgs(null, "head") : buildArgs(null, null);
    // One command per follower node of an instance (ranks 1..nodes-1), same as
    // the plain multi-node branch — each rank's command is distinct.
    const workerArgsByRank = multiNodeInstance
      ? followerRanks(nodeCount).map((r) => buildArgs(null, "worker", r))
      : null;
    const mooncakeVllmConfig = kvStoreStrat.mooncake_vllm_config?.template || {};
    const mooncakeStoreConfig = kvStoreStrat.mooncake_store_config?.config || null;

    // Router construction — mirrors pd_cluster pattern
    const routerPolicy = kvStoreStrat.router?.policy || "cache_aware";
    const routerPort = kvStoreStrat.router?.port || 30080;
    const vllmPort = kvStoreStrat.vllm?.port || 8000;
    const vllmEndpoints = Array.from(
      { length: instances },
      (_, i) => `    --backend-url http://$VLLM_INSTANCE_${i + 1}:${vllmPort} \\`,
    );
    const routerLines = [
      `vllm-router --policy ${routerPolicy} \\`,
      ...vllmEndpoints,
      `    --host $ROUTER_HOST \\`,
      // $ROUTER_PORT (not the literal) so the Endpoints panel's curl/bench
      // target edits also retarget the bind; router.port seeds the default.
      `    --port $ROUTER_PORT \\`,
      `    --cache-threshold 0.5 \\`,
      `    --balance-abs-threshold 4 \\`,
      `    --balance-rel-threshold 1.1`,
    ];
    const routerCommand = routerLines.join("\n");

    return {
      deployType: "kv_store_lb",
      ...nativeTopology(vllmArgs),
      // The strategy each instance runs — surfaced so UI/API consumers can
      // name the composition ("Single-node TEP · Mooncake") without rederiving.
      servingStrategy: strategyName,
      nodeCount,
      instances,
      currentInstance: kvCurrentInstance,
      master: {
        command: kvStoreStrat.mooncake_master?.command || "mooncake_master",
        description: kvStoreStrat.mooncake_master?.description || "",
      },
      store: kvStoreStrat.mooncake_store_config ? {
        command: kvStoreStrat.mooncake_store_config.command,
        description: kvStoreStrat.mooncake_store_config?.description || "",
        config: mooncakeStoreConfig,
        note: kvStoreStrat.mooncake_store_config?.note || "",
      } : null,
      vllm: {
        command: formatCommand(vllmArgs),
        argv: formatArgv(vllmArgs),
        ...(workerArgsByRank ? {
          workerCommand: formatCommand(workerArgsByRank[0]),
          workerArgv: formatArgv(workerArgsByRank[0]),
          workerCommands: workerArgsByRank.map(formatCommand),
          workerArgvs: workerArgsByRank.map(formatArgv),
        } : {}),
        env: buildEnv(null),
        install: resolveBrandInstall(kvStoreStrat.vllm?.install),
      },
      // A single instance needs no LB — clients hit it directly on the vllm
      // port; the router (and its $VLLM_INSTANCE_N naming) only exists at 2+.
      router: instances > 1 ? {
        command: routerCommand,
        install: kvStoreStrat.router?.install || "uv pip install vllm-router",
        port: routerPort,
      } : null,
      mooncakeConfig: mooncakeVllmConfig,
      // Sizing/NIC guidance rendered as # lines above the config heredoc.
      mooncakeConfigNote: kvStoreStrat.mooncake_vllm_config?.note || "",
      ...(presetWarnings.size ? { presetWarnings: [...presetWarnings] } : {}),
    };
  }

  if (deployType === "multi_node" && nodeCount > 1) {
    // Every multi-node strategy renders the same shape: a head (rank 0) plus
    // ONE COMMAND PER FOLLOWER NODE — ranks differ, so a 4-node cluster needs
    // 3 distinct worker commands, not one repeated. Workers add --headless
    // (TP/TEP/PP) or a --data-parallel-start-rank offset (DEP).
    const headArgs = buildArgs(null, "head");
    const workerArgsByRank = followerRanks(nodeCount).map((r) => buildArgs(null, "worker", r));
    return {
      deployType: "multi_node",
      nodeCount,
      ...nativeTopology(headArgs),
      headCommand: formatCommand(headArgs),
      // Rank 1 stays on the singular keys — the long-standing shape consumers
      // (and the JSON API) already read; the full per-rank list rides alongside.
      workerCommand: formatCommand(workerArgsByRank[0]),
      workerCommands: workerArgsByRank.map(formatCommand),
      headArgv: formatArgv(headArgs),
      workerArgv: formatArgv(workerArgsByRank[0]),
      workerArgvs: workerArgsByRank.map(formatArgv),
      env: buildEnv(null),
      ...(presetWarnings.size ? { presetWarnings: [...presetWarnings] } : {}),
    };
  }

  const singleArgs = buildArgs(null, null);
  // Companion processes — helpers that must run alongside `vllm serve` on the
  // same node, rendered as PD-style tabs next to the serve command. Three
  // sources, same gating as their args so a companion never leaks onto an
  // excluded strategy:
  //   - enabled features declaring `companion: { label, description?, command }`
  //   - the active composing KV-offload option (e.g. LMCache's MP server)
  //   - the strategy itself (single_node_dpa_tp's vllm-router)
  // The active preset's `companion_overrides[<id>]` reconfigures one of them
  // (command, description, env); an id it names that isn't running here is
  // reported by resolveCommand.
  const companionOverrides = preset?.companion_overrides || {};
  // An exported variable the command assigns itself would be silently ignored.
  const companionFrom = (id, def) => {
    const { shadowed, ...c } = overrideCompanion(def, companionOverrides[id]);
    for (const key of shadowed || []) {
      presetWarnings.add(`companion_overrides: ${id} env ${key} is assigned by the companion's own command, so the export can't change it; replace the command`);
    }
    return c;
  };
  const companions = (enabledFeatures || []).flatMap((f) => {
    const feat = recipe.features?.[f];
    if (!feat?.companion?.command) return [];
    if (!isFeatureAllowedForStrategy(feat, strategyName)) return [];
    if (!isFeatureSupportedOnHardware(feat, hwProfile, hwProfileId)) return [];
    return [{ feature: f, label: feat.companion.label || f, ...companionFrom(f, feat.companion) }];
  });
  if (kvOpt?.companion?.command) {
    const id = `kv_offload:${kvOffload}`;
    const requires = kvOffloadInstallSteps(kvOpt).map((s) => s.command).join(" && ");
    const c = companionFrom(id, kvOpt.companion);
    companions.push({
      feature: id,
      label: kvOpt.companion.label || kvOffload,
      description: [c.description, requires ? `Requires: ${requires}` : ""].filter(Boolean).join(" "),
      command: c.command,
    });
  }
  // `{dp_size}` and `{port}` resolve against what the engine actually runs
  // with: a preset may narrow DEP below the node (`--data-parallel-size 2`),
  // and a strategy may serve behind the router on another port.
  if (strategy.companion?.command && deployType === "single_node") {
    const id = `strategy:${strategyName}`;
    const c = companionFrom(id, strategy.companion);
    companions.push({
      feature: id,
      label: strategy.companion.label || strategyName,
      after: strategy.companion.start === "after",
      description: [
        c.description,
        strategy.companion.install ? `Requires: ${strategy.companion.install}` : "",
      ].filter(Boolean).join(" ").trim(),
      command: c.command
        .replace(/\{dp_size\}/g, String(lastIntFlag(singleArgs, "--data-parallel-size", gpuCount)))
        .replace(/\{port\}/g, String(servedPort(singleArgs)))
        .trimEnd(),
    });
  }
  // The composing option's `env` values and `setup` lines may name the TP size
  // the engine actually runs with (`{tp_size}`), e.g. a host-side launcher that
  // sizes per-rank resources before `vllm serve` starts.
  const env = buildEnv(null);
  const tpSize = lastFlagValue(singleArgs, "--tensor-parallel-size")
    || lastFlagValue(singleArgs, "-tp") || 1;
  const fillKv = (s) => String(s).replace(/\{tp_size\}/g, String(tpSize));
  for (const k of Object.keys(kvOpt?.env || {})) {
    if (typeof env[k] === "string") env[k] = fillKv(env[k]);
  }
  // The option's install steps and Docker availability ride on the result so
  // renderers outside the builder (JSON API, `.md` / `.json` pages) match it.
  const kvInstall = kvOffloadInstallSteps(kvOpt);
  return {
    deployType,
    ...nativeTopology(singleArgs),
    ...(singlePool ? renderSingleEnginePool(preset, formatArgv(singleArgs), env, poolInputs)
      : { command: formatCommand(singleArgs), argv: formatArgv(singleArgs), env }),
    // Its last line ends with `&&`, so `<setup>` + newline + `<command>` stops
    // before vllm serve when the setup fails (e.g. setvars.sh finds fewer QAT
    // devices than TP_SIZE). kvOffloadOptionErrors keeps that line a command.
    ...(kvOpt?.setup ? { setup: `${fillKv(kvOpt.setup).trimEnd()} &&` } : {}),
    ...(kvInstall.length ? { kvOffloadInstall: kvInstall } : {}),
    ...(kvOpt?.docker === false ? { dockerUnavailable: true } : {}),
    ...(companions.length ? { companions } : {}),
    ...(presetWarnings.size ? { presetWarnings: [...presetWarnings] } : {}),
  };
}
