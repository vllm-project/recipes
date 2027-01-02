// Render a recipe selection into the public JSON API shape. Shared by the
// build (scripts/build-recipes-api.mjs writes the static API from it) and the
// on-demand `/<hf_id>.md` / `.json?<query>` routes, so a rendering means the
// same thing wherever it is read.

import { checkpointLink } from "./checkpoint-link.js";
import { isUncoveredHardware } from "./recipe-coverage.js";
import { BASELINE, effectivePreset, isAscendPoolOption, matchingPoolPresets, presetPoints, resolvePresetKey, withPreset } from "./recipe-presets.js";
import { ADVANCED_OPTIONS } from "./advanced-options.js";
import { pdInstanceIndex, SELECTION_PARAMS } from "./selection-params.js";
import { selectPdDecode } from "./pd-decode-selection.js";
import { pdInstanceTransfer } from "./pd-instances.js";
import { fixedAscendTransfer } from "./motor-router.js";
import { poolClients, renderRecipeClients } from "./recipe-clients.js";
import { AscendMountConflictError } from "./ascend-docker.js";
import { attachPoolContainers } from "./ascend-pool-launch.js";

export { SELECTION_PARAMS };
import { resolveOmniTasks, resolveOmniTaskForHardware } from "./omni-tasks.js";
import {
  MAX_NODES,
  effectivePdPreset,
  pickLinkedSelection,
  presetVariantKey,
  variantUnavailableReason,
  listCompatibleHardware,
  isPrecisionCompatible,
  isHardwareSupported,
  isVariantHardwareSupported,
  needsMultiNode,
  multiNodeUnavailable,
  pdPoolModes,
  pdPcpDeployment,
  pdLayoutRouters,
  fixedPdRoleMode,
  resolveModeKey,
  resolveFrontend,
  hubPipInstall,
  resolveInstall,
  nvidiaNightlyPipInstall,
  maxVersion,
  isFeatureAllowedForVariant,
  resolveOmniCommand,
  isKvOffloadAllowedForStrategy,
  isKvOffloadSupportedForRecipe,
  isKvOffloadBrandSupported,
  isKvOffloadInstallable,
  resolveKvOffloadOption,
  recommendStrategy,
  fitsSingleNode,
  variantVramMinimumGb,
  isHardwareScalable,
  isKvStoreBrandSupported,
  strategyAllowsKvOffload,
  pickFittingVariant,
  pickLinkedVariant,
  variantRunsOnHardware,
  pdFitsSingleNode,
  pdRoleNodes,
  pdPoolDefaultNodes,
  pdRoleValue,
  pdRoleParallelism,
  resolveCommand,
  computeDockerMeta,
  dockerMetaForDevices,
  buildDockerRun,
  buildDockerArgv,
  hardwareInstall,
  hwPipOverride,
  nodesForStrategy,
  isStrategyReachable,
  isStrategySupportedOnHardware,
  effectiveCompatibleStrategies,
} from "./command-synthesis.js";

// Resolve the default NVIDIA Docker image for a recipe, picking the base CUDA
// tag from a `{cu129, cu130}` map if present. Mirrors `computeDockerMeta` in
// CommandBuilder.jsx but only for the NVIDIA path (the canonical default).
export function resolveDockerImage(recipe, baseCuda) {
  const DEFAULT_IMAGE = "vllm/vllm-openai:latest";
  const override = recipe.model?.docker_image;
  if (!override) return DEFAULT_IMAGE;
  if (typeof override === "string") return override;
  if (typeof override !== "object") return DEFAULT_IMAGE;

  const isCudaMap = (v) => v && typeof v === "object" && ("cu129" in v || "cu130" in v);
  const isBrandKeyed = "nvidia" in override || "amd" in override || "tpu" in override || "intel" in override;

  const pickFromCudaMap = (m) => m[baseCuda] || m.cu129 || m.cu130 || DEFAULT_IMAGE;

  if (isBrandKeyed) {
    const nv = override.nvidia;
    if (typeof nv === "string") return nv;
    if (isCudaMap(nv)) return pickFromCudaMap(nv);
    return DEFAULT_IMAGE;
  }
  if (isCudaMap(override)) return pickFromCudaMap(override);
  return DEFAULT_IMAGE;
}

// Synthesize the canonical NVIDIA install commands (pip + docker) for a recipe
// so JSON consumers see the same one-liners the site shows. Mirrors the logic
// in InstallBlock for NVIDIA, with cu130 as the base Docker tag.
// Per-recipe overrides at `model.install` follow the same semantics as the UI:
//   pip: false              → omit the `pip` key
//   pip: { command?, note?} → use overrides; missing fields fall back to defaults
//   (same for docker)
// `extras` carries the recipe's `dependencies` array verbatim.
export function synthesizeInstall(recipe, variant = {}, dockerMeta) {
  const installCfg = resolveInstall(recipe, variant);
  const pipCfg = installCfg.pip;
  const dockerCfg = installCfg.docker;

  const v = maxVersion(recipe.model?.min_vllm_version, variant.min_vllm_version) || "";
  const nightlyRequired = variant.nightly_required === true || recipe.model?.nightly_required === true;
  const baseCuda = "cu130";

  const out = {};

  if (pipCfg !== false) {
    const nightlyPip = nightlyRequired ? nvidiaNightlyPipInstall(v) : null;
    const defaultPipCmd = nightlyPip?.command ?? `uv venv\nsource .venv/bin/activate\nuv pip install -U vllm --torch-backend auto`;
    const command = (pipCfg && pipCfg.command) || defaultPipCmd;
    const note = (pipCfg && pipCfg.note) || nightlyPip?.note;
    out.pip = note ? { command, note } : { command };
  }

  if (dockerCfg !== false && dockerMeta?.dockerEnabled !== false) {
    const defaultDockerCmd = `docker pull ${dockerMeta?.image || resolveDockerImage(recipe, baseCuda)}`;
    const command = (dockerCfg && dockerCfg.command) || defaultDockerCmd;
    const note = dockerCfg && dockerCfg.note;
    out.docker = note ? { command, note } : { command };
  }

  if (Array.isArray(recipe.dependencies) && recipe.dependencies.length) {
    out.extras = recipe.dependencies;
  }

  return Object.keys(out).length ? out : undefined;
}

// Mirror CommandBuilder.jsx: features default to (all) − (opt_in_features) −
// (hardware_opt_in_features[hw]). A variant can force an otherwise opt-in
// feature on by declaring `default_modes.<feature>` — e.g. a fused DSpark
// checkpoint should render with its DSpark config in the recommended command.
export function defaultFeaturesFor(recipe, hwId, variantKey = "default") {
  const optIn = new Set(recipe.opt_in_features || []);
  for (const f of recipe.hardware_opt_in_features?.[hwId] || []) optIn.add(f);
  const variant = recipe.variants?.[variantKey] || {};
  const forced = new Set(Object.keys(variant.default_modes || {}));
  return Object.keys(recipe.features || {}).filter((f) =>
    isFeatureAllowedForVariant(variant, f) && (forced.has(f) || !optIn.has(f)));
}

// Wrap a rendered (command, argv) pair in `docker run`. Returns
// { docker_command, docker_argv } so each form has its docker counterpart.
// `docker` is a PD KV connector's container needs ({ host_network, flags }).
export function dockerize(command, argv, env, dockerMeta, port = null, docker = null, quoteEnv = false) {
  if (dockerMeta.dockerEnabled === false) return { docker_command: null, docker_argv: null };
  const hostNetwork = !!docker?.host_network;
  const extraFlags = docker?.flags || [];
  return {
    docker_command: buildDockerRun({ ...dockerMeta, command, env, port, hostNetwork, extraFlags, quoteEnv }),
    docker_argv: buildDockerArgv({ argv, env, meta: dockerMeta, port, hostNetwork, extraFlags }),
  };
}

// Pick the per-role node count for a `pd_cluster` rendering.
//   null   → co-located on a single node (variant fits the 2× PD VRAM budget)
//   {prefill,decode} → one full node per role × N: ceil(variant.vram_minimum_gb /
//                       hwProfile.vram_gb), raised to the recipe's per-role `nodes`
//                       unless an explicit TP×PP layout sizes that role
//   "skip" → would need >4 nodes per role; don't emit a fantasy cluster
// Each role is then grown to clear its parallelism's `strategy_min_gpus` floor,
// matching what the builder renders.
export function pickPdNodes(hwProfile, variant, baseRecipe, strategies, hwId, presetPick = undefined, pointPick = undefined, variantKey = undefined) {
  // The pd_cluster preset this rendering bakes in may own the pools' topology.
  const presetKey = resolvePresetKey(baseRecipe, hwId, "pd_cluster", presetPick, variantKey);
  const eff = effectivePdPreset(baseRecipe.presets?.[presetKey], pointPick, baseRecipe, strategies?.pd_cluster, hwProfile, hwId);
  if (eff?.shared_node) return { prefill: 1, decode: 1 };
  const recipe = withPreset(baseRecipe, presetKey, hwId, "pd_cluster", { variantKey, effectivePreset: eff });
  // Preserve the authored node counts for fixed layouts and explicit pipeline parallelism.
  const roles = ["prefill", "decode"];
  const hasDevices = roles.some((r) => eff?.roles?.[r]?.devices != null);
  const usesPcp = pdRoleValue(recipe, "prefill", "pcp", hwProfile, hwId) > 1;
  const hasInstances = roles.some((r) => eff?.roles?.[r]?.instances?.length);
  const usesExplicitDp = roles.some((r) => fixedPdRoleMode(recipe, r, hwProfile, hwId));
  const fixedTopology = usesPcp || hasDevices || hasInstances || usesExplicitDp;
  const declared = Object.fromEntries(roles.map((r) => [r,
    fixedTopology || pdRoleValue(recipe, r, "pp", hwProfile, hwId) != null ? pdRoleNodes(recipe, r, hwProfile, hwId) : undefined,
  ]));
  const presetSizesPools = roles.some((r) => eff?.roles?.[r]?.nodes != null);
  const sizesPools = roles.some((r) => declared[r] != null);
  if (!fixedTopology && !sizesPools && !presetSizesPools && pdFitsSingleNode(hwProfile, variant, hwId)) return null;
  const nodeVram = typeof hwProfile?.vram_gb === "number" ? hwProfile.vram_gb : 0;
  const modelVram = variantVramMinimumGb(variant, hwId);
  if (!fixedTopology && !sizesPools && (nodeVram <= 0 || modelVram <= 0)) return null;
  const nodesPerRole = nodeVram > 0 && modelVram > 0 ? Math.ceil(modelVram / nodeVram) : 1;
  if (nodesPerRole > 4 && roles.some((r) => declared[r] == null)) return "skip";
  const floored = (role) => {
    const par = pdRoleParallelism(recipe, strategies?.pd_cluster, role, hwProfile, hwId);
    const devices = eff?.roles?.[role]?.devices;
    const nodes = hasDevices ? pdPoolDefaultNodes(recipe, role, hwProfile, hwId, variant, devices)
      : declared[role] ?? Math.max(nodesPerRole, pdRoleNodes(recipe, role, hwProfile, hwId) ?? 0);
    return Math.max(nodes, nodesForStrategy(recipe, par, devices?.length ?? hwProfile.gpu_count, hwId));
  };
  return { prefill: floored("prefill"), decode: floored("decode") };
}

// Render one (recipe × variant × strategy × hardware × nodeCount) into the
// public JSON shape — handles all three deploy_types (single_node, multi_node,
// pd_cluster), snake_cases the keys, and attaches docker_run wrappers
// alongside the pip-mode command/argv. The `features` argument controls
// command synthesis but is intentionally NOT echoed back in the output —
// agents read the actual args from `command`/`argv`.
//
// `opts` carries the rest of a builder selection (resolveSelection reads it
// from a page URL): { modes, advancedArgs, kvInstances, frontend, pdRouter,
// pdTransport, dcp, pdConnector, linked, out }. The preset's `select` fills
// these in, except for the params in `linked` — the ones the URL set
// explicitly, which stay as linked, as the builder treats them on first
// render. `out` receives the choices the rendering ended up with.
export function renderCommand(recipe, variantKey, strategy, hwId, nodeCount, features, strategies, taxonomy, pdNodes = null, kvOffload = null, presetPick = undefined, pointPick = undefined, strict = false, opts = {}) {
  // The preset in effect (the default here unless one is picked) implies
  // builder choices — frontend, PD router, features, DCP, KV offload — which
  // the rendering applies the way the builder does.
  const baseVariant = recipe.variants?.[variantKey] || recipe.variants?.default || {};
  const linked = opts.linked || new Set();
  let presetKey = resolvePresetKey(recipe, hwId, strategy, presetPick, variantKey);
  const candidate = recipe.presets?.[presetKey];
  if (linked.has("kv_offload") && (candidate?.pd_launch || candidate?.single_engine_pool)
      && kvOffload !== candidate.select?.kv_offload) presetKey = BASELINE;
  const activePreset = effectivePreset(recipe.presets?.[presetKey], pointPick);
  const sel = activePreset?.select || {};
  const pick = (param, selValue, optValue) => (linked.has(param) ? optValue : (selValue ?? optValue));
  let feats = [...features];
  const modes = { ...(opts.modes || {}) };
  if (!linked.has("features")) {
    for (const [f, v] of Object.entries(sel.features || {})) {
      if (!recipe.features?.[f]) continue;
      if (v === false) feats = feats.filter((x) => x !== f);
      else {
        if (!feats.includes(f)) feats.push(f);
        if (typeof v === "string" && !linked.has("fmode")) modes[f] = v;
      }
    }
  }
  const selKv = !linked.has("kv_offload") && sel.kv_offload && sel.kv_offload !== "off" ? sel.kv_offload : null;
  // A multi-node preset's node count, as the builder applies it.
  if (Number.isInteger(sel.nodes) && !linked.has("nodes") && strategies[strategy]?.deploy_type === "multi_node") {
    nodeCount = recipe.meta?.supported_variants?.[hwId]
      ? Math.max(sel.nodes, nodesForStrategy(recipe, strategy, taxonomy.hardware_profiles[hwId].gpu_count, hwId))
      : sel.nodes;
  }
  feats = feats.filter((f) => isFeatureAllowedForVariant(baseVariant, f));
  // A preset that pins its own image may name a frontend the variant's lacks.
  const mounted = withPreset(recipe, presetKey, hwId, strategy, { variantKey, point: pointPick });
  const applied = {
    features: feats, modes, kvOffload: kvOffload ?? selKv, nodeCount,
    frontend: resolveFrontend(recipe, pick("frontend", sel.frontend, opts.frontend), taxonomy, mounted.variants?.[variantKey] || baseVariant),
    pdRouter: pick("pd_router", sel.pd_router, opts.pdRouter) ?? null,
    dcp: pick("dcp", sel.dcp, opts.dcp) ?? null,
    pdConnector: pick("pd_connector", sel.pd_connector, opts.pdConnector) ?? null,
  };
  const routers = fixedAscendTransfer(activePreset, taxonomy.hardware_profiles[hwId])?.routers;
  const poolPreset = activePreset?.pd_launch && activePreset;
  if (poolPreset) {
    if (!routers) applied.pdRouter = sel.pd_router;
    applied.pdConnector = sel.pd_connector;
    applied.dcp = poolPreset.roles.decode.dcp ?? sel.dcp ?? 1;
  }
  // Preview the usable configuration after applying the preset's defaults.
  // Strict builds still validate exactly what the author declared.
  if (!poolPreset && !strict && strategy === "pd_cluster" && applied.kvOffload) {
    const pdRecipe = withPreset(recipe, presetKey, hwId, strategy, { variantKey, point: pointPick });
    if (pdPcpDeployment(pdRecipe, taxonomy.hardware_profiles?.[hwId], hwId, sel)) {
      applied.unavailableKvOffload = applied.kvOffload;
      applied.kvOffload = null;
    }
  }
  if (opts.out) Object.assign(opts.out, applied);
  const synthesize = (pools = pdNodes, router = applied.pdRouter) => resolveCommand(
    recipe, variantKey, strategy, hwId, feats, strategies, taxonomy, opts.advancedArgs || [], nodeCount, pools,
    modes, applied.kvOffload, opts.kvInstances ?? null, applied.frontend,
    router, opts.pdTransport ?? "http", applied.dcp, presetKey, pointPick, applied.pdConnector, opts.poolInputs
  );
  const failed = (e) => {
    if (e instanceof AscendMountConflictError) {
      const preset = presetKey && presetKey !== BASELINE ? ` / ${presetKey}${pointPick ? "@" + pointPick : ""}` : "";
      throw new AscendMountConflictError(`${recipe.hf_id} (${variantKey} / ${hwId} / ${strategy}${preset}): ${e.message}`, { cause: e });
    }
    // A preset is authored config with nothing to fall back to: fail the build
    // (and the source repo's PR check) rather than drop its rendering.
    if (strict) throw new Error(`Invalid preset ${presetPick}${pointPick ? ` at point ${pointPick}` : ""} in ${recipe.hf_id} (${hwId} / ${strategy}): ${e.message}`);
    console.warn(`  ⚠ command synthesis failed for ${recipe.hf_id} / ${variantKey} / ${strategy}: ${e.message}`);
    return null;
  };
  let result;
  try {
    const selected = selectPdDecode(pdNodes, !strict && opts.decodeOptions, synthesize,
      (role) => !strict && linked.has(`${role}_nodes`));
    result = selected.result;
    pdNodes = selected.pools;
    // Validate every advertised router at build time, but publish only the default.
    if (strict && routers) {
      for (const router of routers) {
        const candidate = router === applied.pdRouter ? result : synthesize(pdNodes, router);
        if (candidate.pdRouter !== router) throw new Error(candidate.routerUnavailableReason || `Cannot render PD router ${router}`);
      }
    }
    if (selected.reason || Object.keys(selected.restored).length) {
      Object.assign(applied, { pdNodes, decodeModeReason: selected.reason, restoredNodes: selected.restored });
    }
  } catch (e) {
    return failed(e);
  }
  if (!result) return null;
  if (isAscendPoolOption(applied.kvOffload) && !result.singleEnginePool && !result.pdLaunch) {
    if (strict) throw new Error(`Invalid preset ${presetKey}: no qualified pool launch for ${applied.kvOffload}`);
    applied.unavailableKvOffload = applied.kvOffload;
    applied.kvOffload = null;
  }
  if (result.sharedNode) applied.nodeCount = 1;
  else if (result.prefill?.instanceCount || result.decode?.instanceCount) {
    applied.nodeCount = result.prefill.nodes * (result.prefill.instanceCount ?? 1) + result.decode.nodes * (result.decode.instanceCount ?? 1);
  }
  else if (result.pdLaunch) {
    applied.nodeCount = result.nodeCount;
    applied.pdNodes = Object.fromEntries(["prefill", "decode"].map((role) => [role, {
      nodes: result[role].nodes, rank: result[role].currentNode, parallelism: result[role].parallelism,
    }]));
  }
  if (result.frontendRequired) applied.frontend = result.frontendRequired;
  if (result.pdRouter) applied.pdRouter = result.pdRouter;
  if (applied.pdConnector === "mooncake_ascend") applied.pdConnector = result.kvConnector?.selected ?? null;
  if (opts.out) Object.assign(opts.out, applied);
  if (strict && ["ascend", "motor"].includes(sel.pd_router) && result.routerUnavailableReason) {
    throw new Error(`Invalid preset ${presetPick}${pointPick ? ` at point ${pointPick}` : ""} in ${recipe.hf_id} (${hwId} / ${strategy}): ${result.routerUnavailableReason}`);
  }
  // A preset that names its KV transfer connector must get it.
  if (strict && sel.pd_connector && result.kvConnector?.unavailableReason) {
    throw new Error(`Invalid preset ${presetPick}${pointPick ? ` at point ${pointPick}` : ""} in ${recipe.hf_id} (${hwId} / ${strategy}): ${result.kvConnector.unavailableReason}`);
  }
  if (strict && result.parserWarnings?.length) {
    throw new Error(`Invalid preset ${presetPick}${pointPick ? ` at point ${pointPick}` : ""} in ${recipe.hf_id} (${hwId} / ${strategy}): ${result.parserWarnings.join("; ")}`);
  }
  // Synthesis skips a json_args edit to a connector the config doesn't have
  // (the builder renders that state on its way to the preset's `select`). With
  // the preset's own `select` applied, as here, it means a misspelled connector
  // or a `select` that doesn't turn its KV option on.
  if (strict && result.presetWarnings?.length) {
    throw new Error(`Invalid preset ${presetPick}${pointPick ? ` at point ${pointPick}` : ""} in ${recipe.hf_id} (${hwId} / ${strategy}): ${result.presetWarnings.join("; ")}`);
  }

  const hwProfile = taxonomy.hardware_profiles?.[hwId] || {};
  // A preset's engine image pins this GPU's docker command.
  const pinned = result.preset?.image?.vllm;
  const variant = baseVariant;
  const dockerMeta = computeDockerMeta(recipe, variant, hwProfile, hwId, taxonomy, pinned);
  const env = result.env || {};
  const clients = result.pdLaunch ? poolClients(recipe, result, opts.poolInputs) : renderRecipeClients(recipe, variantKey, result);

  const hwPip = hwPipOverride(hardwareInstall(recipe, recipe.variants?.[variantKey], taxonomy.hardware_profiles?.[hwId], hwId));
  const link = checkpointLink(recipe, baseVariant, taxonomy);
  const hubInstall = hubPipInstall(recipe, variant, hwProfile, hwId, taxonomy);
  const base = {
    hardware: hwId,
    ...(routers && { supported_pd_routers: routers }),
    ...(dockerMeta.vllmVersion && !result.dockerUnavailable ? { docker_vllm_version: dockerMeta.vllmVersion } : {}),
    strategy,
    variant: variantKey,
    hub: baseVariant.hub || "huggingface",
    checkpoint_url: link?.href,
    ...(!result.pdLaunch && !result.singleEnginePool && hubInstall ? { hub_install: hubInstall } : {}),
    ...(result.pcp > 1 && { tp: result.tp, pcp: result.pcp }),
    ...(result.instanceTopology && { instance_topology: result.instanceTopology }),
    node_count: applied.nodeCount,
    deploy_type: result.deployType,
    // The tuned preset baked into this rendering (its default for this
    // hardware + strategy); absent when the baseline renders.
    ...(result.preset && result.preset.selected !== "baseline" ? { preset: result.preset.selected } : {}),
    ...(result.preset?.point?.selected && result.preset.selected !== "baseline" ? { preset_point: result.preset.point.selected } : {}),
    env,
    docker_image: dockerMeta.image,
    // A hardware-specific installer takes precedence over the variant's.
    ...(result.pdLaunch || result.singleEnginePool ? {} : hwPip ? { install: { pip: hwPip } }
      : variant.install ? { install: synthesizeInstall(recipe, variant, dockerMeta) } : {}),
    ...(clients ? { clients } : {}),
  };
  if (result.deployType === "multi_node") {
    const docker = result.instanceTopology ? { host_network: true } : null;
    const head = dockerize(result.headCommand, result.headArgv, env, dockerMeta, null, docker);
    const worker = dockerize(result.workerCommand, result.workerArgv, env, dockerMeta, null, docker);
    // `worker_*` (singular) is rank 1; the plural arrays hold EVERY follower
    // rank (1..node_count-1) — a 4-node cluster needs three different worker
    // commands, so an agent must not replay rank 1 on every node.
    const workerCommands = result.workerCommands || [result.workerCommand];
    const workerArgvs = result.workerArgvs || [result.workerArgv];
    const workerDockers = workerCommands.map((cmd, i) =>
      dockerize(cmd, workerArgvs[i], env, dockerMeta, null, docker)
    );
    return {
      ...base,
      head_command: result.headCommand,
      worker_command: result.workerCommand,
      worker_commands: workerCommands,
      head_argv: result.headArgv,
      worker_argv: result.workerArgv,
      worker_argvs: workerArgvs,
      head_docker_command: head.docker_command,
      worker_docker_command: worker.docker_command,
      worker_docker_commands: workerDockers.map((w) => w.docker_command),
      head_docker_argv: head.docker_argv,
      worker_docker_argv: worker.docker_argv,
      worker_docker_argvs: workerDockers.map((w) => w.docker_argv),
    };
  }
  if (result.singleEnginePool) {
    return { ...base, kv_offload: result.singleEnginePool.backend, single_engine_pool: result.singleEnginePool,
      command: result.command, argv: result.argv, ...(result.companions && { companions: result.companions }) };
  }
  if (result.deployType === "pd_cluster") {
    if (result.pdLaunch) {
      return { ...base, pd_router: result.pdRouter, pd_connector: result.kvConnector.selected,
        kv_offload: result.pdLaunch.backend,
        pd_launch: attachPoolContainers(result.pdLaunch, dockerMeta, dockerMetaForDevices),
        prefill: result.prefill, decode: result.decode, router: result.router };
    }
    const docker = result.kvConnector?.docker;
    const hasInstances = !!(result.prefill.instanceCount || result.decode.instanceCount);
    const renderNode = (role, node) => {
      const { command, argv, env } = node;
      const port = docker?.host_network || result.prefill.devices || result.decode.devices || result[role].instanceCount ? null : (role === "prefill" ? 8001 : 8002);
      return { command, argv, env, ...dockerize(command, argv, env, dockerMetaForDevices(dockerMeta, node.devices), port, docker, hasInstances) };
    };
    const renderRole = (role) => {
      const current = result[role];
      // Layout/control state stays internal; this is the published contract.
      const fields = ["nodes", "parallelism", "devices", "tp", "pp", "dpLocal", "dpSize", "poolGpus", "currentNode", "startRank"];
      if (result.prefill.pcp > 1) fields.push("pcp");
      const meta = Object.fromEntries(fields.filter((k) => current[k] !== undefined).map((k) => [k, current[k]]));
      if (current.instanceTopology) meta.instance_topology = current.instanceTopology;
      const raw = pdNodes?.[role];
      const selection = typeof raw === "number" ? { nodes: raw } : (raw || {});
      const renderInstance = (instance_index) => {
        let engineId;
        const node_commands = Array.from({ length: Math.max(1, current.nodes) }, (_, rank) => {
          let node = current;
          if (rank !== current.currentNode || instance_index !== (current.currentInstance ?? 0)) {
            node = result.pdNodeCommand ? result.pdNodeCommand(role, instance_index, rank) : synthesize({
              ...pdNodes,
              [role]: { ...selection, nodes: current.nodes, parallelism: current.parallelism, rank },
            })[role];
          }
          if (rank === 0) engineId = node.engineId;
          return { node_rank: rank, ...renderNode(role, node) };
        });
        return { instance_index, ...(engineId != null && { engine_id: engineId }), node_commands };
      };
      if (current.instanceCount) {
        const instances = Array.from({ length: current.instanceCount }, (_, index) => renderInstance(index));
        return { ...meta, ...renderNode(role, current), current_instance: current.currentInstance,
          node_commands: instances[current.currentInstance].node_commands, instances };
      }
      return { ...meta, ...renderNode(role, current), node_commands: renderInstance(0).node_commands };
    };
    let prefill, decode;
    try {
      prefill = renderRole("prefill");
      decode = renderRole("decode");
    } catch (e) {
      return failed(e);
    }
    return {
      ...base,
      ...(result.sharedNode && { shared_node: true }),
      pd_router: result.pdRouter ?? (result.orchestrator === "vllm-router" ? "vllm" : result.orchestrator),
      pd_connector: result.kvConnector?.selected ?? null,
      // Launch steps around the pools, in order: a composed Mooncake store
      // (config, master, store), the orchestrator's control plane (Dynamo's
      // etcd) and installs, then the pools, the router, worker registration.
      ...(result.mooncake ? { mooncake: result.mooncake } : {}),
      ...(result.infra ? { infra: result.infra } : {}),
      ...(result.dynamoInstall?.length ? { orchestrator_install: result.dynamoInstall } : {}),
      ...(result.workerInstall ? { worker_install: result.workerInstall } : {}),
      prefill,
      decode,
      router: result.router,
      router_config: result.routerConfig,
      ...(result.routerUnavailableReason ? { router_unavailable_reason: result.routerUnavailableReason } : {}),
      ...(result.parserWarnings?.length ? { parser_warnings: result.parserWarnings } : {}),
      ...(result.registration ? { registration: result.registration } : {}),
    };
  }
  if (result.deployType === "kv_store_lb") {
    const docker = result.instanceTopology && result.nodeCount > 1 ? { host_network: true } : null;
    // Instance env lives on result.vllm (not result.env). `instances` is how
    // many engines sit behind the router; `node_count` is nodes PER INSTANCE
    // (worker command present when an instance spans >1 node). Mooncake
    // COMPOSES with a serving strategy: `strategy` names the kv deployment
    // (the alternatives key) and `serving_strategy` the parallelism layout
    // each instance actually runs.
    const vllmDocker = result.vllm?.command && result.vllm?.argv
      ? dockerize(result.vllm.command, result.vllm.argv, result.vllm.env || {}, dockerMeta, null, docker)
      : {};
    // Worker gets the same docker wrap as the head — mirrors the multi_node
    // branch's head/worker docker pair.
    const vllmWorkerDocker = result.vllm?.workerCommand && result.vllm?.workerArgv
      ? dockerize(result.vllm.workerCommand, result.vllm.workerArgv, result.vllm.env || {}, dockerMeta, null, docker)
      : {};
    // Per-rank follower commands for instances spanning >1 node (same
    // singular-is-rank-1 / plural-is-every-rank convention as multi_node).
    const vllmWorkerCommands = result.vllm?.workerCommands || null;
    const vllmWorkerArgvs = result.vllm?.workerArgvs || null;
    const vllmWorkerDockers = vllmWorkerCommands
      ? vllmWorkerCommands.map((cmd, i) =>
          dockerize(cmd, vllmWorkerArgvs?.[i], result.vllm.env || {}, dockerMeta, null, docker))
      : null;
    return {
      ...base,
      strategy: kvOffload || base.strategy,
      serving_strategy: result.servingStrategy || base.strategy,
      // The kv deployment's own vLLM floor (MooncakeStoreConnector ships in
      // 0.21.0+) — consumers should take max(recipe, variant, this).
      kv_min_vllm_version: (kvOffload && strategies[kvOffload]?.min_vllm_version) || null,
      env: result.vllm?.env || {},
      node_count: result.nodeCount,
      instances: result.instances,
      vllm_command: result.vllm?.command,
      vllm_argv: result.vllm?.argv,
      vllm_worker_command: result.vllm?.workerCommand || null,
      vllm_worker_commands: vllmWorkerCommands,
      vllm_worker_argv: result.vllm?.workerArgv || null,
      vllm_worker_argvs: vllmWorkerArgvs,
      vllm_worker_docker_command: vllmWorkerDocker.docker_command ?? null,
      vllm_worker_docker_argv: vllmWorkerDocker.docker_argv ?? null,
      vllm_worker_docker_commands: vllmWorkerDockers?.map((w) => w.docker_command ?? null) ?? null,
      vllm_worker_docker_argvs: vllmWorkerDockers?.map((w) => w.docker_argv ?? null) ?? null,
      // Extra pip dep for the instances (MooncakeStoreConnector imports the
      // mooncake package) — same field the UI's "Requires:" hint consumes.
      vllm_install: result.vllm?.install || null,
      vllm_docker_command: vllmDocker.docker_command ?? null,
      vllm_docker_argv: vllmDocker.docker_argv ?? null,
      master: result.master,
      store: result.store || null,
      router: result.router,
      mooncake_config: result.mooncakeConfig,
      mooncake_config_note: result.mooncakeConfigNote || "",
    };
  }
  return {
    ...base,
    command: result.command,
    argv: result.argv,
    // A KV Offload option's shell lines, run after the env exports and right
    // before `vllm serve` (e.g. IAXL's `source setvars.sh`).
    ...(result.setup ? { setup: result.setup } : {}),
    ...(result.kvOffloadInstall ? { kv_offload_install: result.kvOffloadInstall } : {}),
    // No published image carries the option (`docker: false`), so there is
    // no docker equivalent to offer.
    ...(result.dockerUnavailable
      ? { docker_image: null, docker_command: null, docker_argv: null }
      : dockerize(result.command, result.argv, env, dockerMeta)),
    // Companion processes (feature `companion:` or the active kv_offload
    // option's, e.g. LMCache's `lmcache server`) — run alongside `vllm serve`
    // on the same node, in their own terminal.
    ...(result.companions ? { companions: result.companions } : {}),
  };
}

// Build the canonical "recommended" rendering plus per-strategy alternatives
// for one variant of a recipe ON A SPECIFIC HARDWARE. Inlines the strategy/
// hardware spec used by the recommended choice so agents don't need to fetch
// /strategies/<id>.json or /taxonomy.json. Returns
// { recommended, alternatives: { <strategy>: <rendered> } } where the caller
// writes each alternative to its own file and replaces it with a path link.
// Null for omni recipes or unknown variants.
export function buildVariantRendering(recipe, variantKey, hwId, strategies, taxonomy, allowVariantFallback = false) {
  let variant = recipe.variants?.[variantKey];
  if (!variant) return null;
  if ((recipe.meta?.tasks || []).includes("omni")) return null;

  const hwProfile = taxonomy.hardware_profiles?.[hwId] || {};
  const scalable = isHardwareScalable(hwProfile);
  const scoped = recipe.meta?.supported_variants?.[hwId];
  // Parent JSON hardware links follow the same variant choice as page links.
  // Promoted checkpoint endpoints must retain their explicit variant.
  if (allowVariantFallback) {
    const linkedVariant = pickLinkedVariant(recipe, null, hwId, taxonomy.hardware_profiles);
    if (recipe.variants?.[linkedVariant]) {
      variantKey = linkedVariant;
      variant = recipe.variants[linkedVariant];
    }
  }
  if (scoped && variantUnavailableReason(recipe, variantKey, hwId, hwProfile)) return null;
  if (!variantRunsOnHardware(hwProfile, variant, hwId)) {
    const fitting = allowVariantFallback ? pickFittingVariant(recipe, hwProfile, hwId) : null;
    if (!fitting) return null;
    variantKey = fitting;
    variant = recipe.variants[fitting];
  }
  // kv_store_lb strategies apply to every non-omni recipe by default — no
  // compatible_strategies opt-in (mirrors the UI's KV Offload row; omni
  // recipes already returned null above). Deduped in case a recipe still
  // names them explicitly.
  const kvStoreIds = Object.keys(strategies).filter(
    (s) => strategies[s].deploy_type === "kv_store_lb"
  );
  // Nodes to render a strategy at: its usual count, grown to clear any
  // `strategy_min_gpus` floor. Same helper the builder's Nodes pills use.
  const nodesFor = (s) => Math.max(
    strategies[s]?.deploy_type === "multi_node" ? 2 : 1,
    nodesForStrategy(recipe, s, hwProfile.gpu_count, hwId),
  );
  const compatible = [...new Set([
    ...effectiveCompatibleStrategies(recipe),
    ...kvStoreIds,
  ])].filter((s) => {
    // Mirrors the UI's KV Offload gating: Mooncake renders on scalable
    // NVIDIA/AMD hardware (the transfer engine has no CPU/TPU build) unless
    // the recipe opts that GPU out (`unsupported`) under
    // kv_cache_strategy_hardware.
    if (strategies[s]?.deploy_type === "kv_store_lb") {
      return scalable && isKvStoreBrandSupported(hwProfile)
        && recipe.kv_cache_strategy_hardware?.[s]?.[hwId] !== "unsupported";
    }
    // Serving-strategy per-GPU gate: compatible_strategies membership is the
    // default (listed = supported everywhere, unlisted = nowhere), and
    // `strategy_hardware` overrides per hardware in either direction — maps
    // take the variant-`tp` keyspace (exact GPU id > generation > brand >
    // `default`).
    if (!isStrategySupportedOnHardware(recipe, s, hwProfile, hwId)) return false;
    // Same GPU floor the builder applies (`strategy_min_gpus`).
    if (!isStrategyReachable(recipe, s, strategies[s]?.deploy_type, hwProfile.gpu_count, hwId)) return false;
    return scalable || (!s.startsWith("multi_node_") && s !== "pd_cluster");
  });
  if (scoped && !compatible.some((s) => strategies[s] && strategies[s].deploy_type !== "kv_store_lb")) return null;
  const supportsMultiNode = scalable && compatible.some((s) => s.startsWith("multi_node_"));
  const baseNodeCount = !fitsSingleNode(hwProfile, variant, hwId) && supportsMultiNode ? 2 : 1;
  let recommendedStrategy = recommendStrategy(recipe, hwProfile, baseNodeCount);
  // Never recommend a strategy this GPU can't actually run — opted out via
  // strategy_hardware, or unreachable under its `strategy_min_gpus` floor
  // (e.g. a single-node layout on a GPU whose floor spans several nodes).
  // Both are already excluded from `compatible`, so membership is the test.
  if (!compatible.includes(recommendedStrategy)) {
    recommendedStrategy = compatible.find(
      (s) => strategies[s]?.deploy_type !== "kv_store_lb" && s !== "pd_cluster"
    ) || compatible.find((s) => strategies[s]?.deploy_type !== "kv_store_lb")
      || recommendedStrategy;
  }
  // Grow to whatever the recommended strategy's floor demands, so the headline
  // rendering never sits below its own bar.
  const recommendedNodeCount = Math.max(baseNodeCount, nodesFor(recommendedStrategy));
  const recommendedFeatures = defaultFeaturesFor(recipe, hwId, variantKey);

  // PD's node-count is independent of nodeCount — it lives in pdNodes per role.
  const recommendedPdNodes = recommendedStrategy === "pd_cluster"
    ? pickPdNodes(hwProfile, variant, recipe, strategies, hwId, undefined, undefined, variantKey)
    : null;
  if (recommendedPdNodes === "skip") return null;

  const recommended = renderCommand(
    recipe, variantKey, recommendedStrategy, hwId, recommendedNodeCount,
    recommendedFeatures, strategies, taxonomy, recommendedPdNodes
  );
  if (!recommended) return null;

  recommended.strategy_spec = strategies[recommendedStrategy];
  // A model-specific recommendation should advertise only the routers it can run.
  if (recommendedStrategy === "pd_cluster" && recommended.strategy_spec.motor
      && !recommended.supported_pd_routers?.includes("motor")) {
    const spec = structuredClone(recommended.strategy_spec);
    delete spec.motor;
    const connector = spec.connectors?.mooncake_ascend;
    if (connector?.routers) connector.routers = connector.routers.filter((r) => r !== "motor");
    recommended.strategy_spec = spec;
  }
  recommended.hardware_profile = hwProfile;

  // Serving strategy for a Mooncake composition at a given nodes-per-instance
  // count: the recommendation for that node count, skipping PD (PD × Mooncake
  // is a MultiConnector composition the interactive builder renders; the
  // API's pd_cluster entry stays the plain Nixl deployment) and falling back
  // to the first compatible serving strategy that fits.
  const kvServingFor = (nc) => {
    const ok = (id) => {
      const d = strategies[id]?.deploy_type;
      if (!strategies[id] || d === "pd_cluster" || d === "kv_store_lb") return false;
      if (scoped && !compatible.includes(id)) return false;
      if (!strategyAllowsKvOffload(strategies[id])) return false;
      return nc > 1 ? d === "multi_node" : d !== "multi_node";
    };
    const rec = recommendStrategy(recipe, hwProfile, nc);
    if (ok(rec)) return rec;
    return effectiveCompatibleStrategies(recipe).find(ok) || null;
  };

  const alternatives = {};
  for (const s of compatible) {
    if (s === recommendedStrategy) continue;
    let nc;
    let pdNodes = null;
    let servingStrategy = s;
    let kvOffload = null;
    if (s === "pd_cluster") {
      pdNodes = pickPdNodes(hwProfile, variant, recipe, strategies, hwId, undefined, undefined, variantKey);
      if (pdNodes === "skip") continue;
      nc = 1;
    } else if (strategies[s]?.deploy_type === "kv_store_lb") {
      // nc = nodes PER INSTANCE (the instance count defaults inside
      // resolveCommand). Single-node instances unless the variant needs
      // multi-node sharding to fit at all. Mooncake composes with a serving
      // strategy — the kv id rides in via kvOffload, never as the strategy.
      nc = scoped ? recommendedNodeCount : (fitsSingleNode(hwProfile, variant, hwId) ? 1 : 2);
      servingStrategy = kvServingFor(nc);
      if (!servingStrategy && nc === 2) {
        // No multi_node_* strategy to shard with — fall back to single-node
        // instances rather than dropping the kv rendering: VRAM is a display
        // hint in this repo, never a hard gate.
        nc = 1;
        servingStrategy = kvServingFor(1);
      }
      if (!servingStrategy) continue;
      // Each instance still owes its serving strategy's GPU floor (K3 on H100:
      // 4 nodes per instance, not the plain doesn't-fit 2) — growing a
      // multi-node instance keeps that same strategy valid.
      if (strategies[servingStrategy]?.deploy_type === "multi_node") {
        nc = Math.max(nc, nodesForStrategy(recipe, servingStrategy, hwProfile.gpu_count, hwId));
      }
      kvOffload = s;
    } else {
      nc = nodesFor(s);
    }
    const feats = defaultFeaturesFor(recipe, hwId, variantKey);
    const rendered = renderCommand(recipe, variantKey, servingStrategy, hwId, nc, feats, strategies, taxonomy, pdNodes, kvOffload);
    if (rendered) alternatives[s] = rendered;
  }
  return { recommended, alternatives };
}


const parseIntParam = (v) => {
  const n = parseInt(v ?? "", 10);
  return Number.isFinite(n) ? n : null;
};

function pdNodeCountReason(value, nodes, selectedDevices) {
  const requested = Number(value);
  if (!Number.isInteger(requested) || requested < 1) return "not a positive whole number of nodes";
  if (requested > MAX_NODES) {
    return `above the ${MAX_NODES}-node URL limit` + (nodes > MAX_NODES ? ` (the pool requires at least ${nodes} nodes)` : "");
  }
  if (nodes > requested) {
    return selectedDevices ? "below the node count needed with the selected devices per node"
      : "below the node count needed to meet this pool's minimum device count";
  }
  return "outside the selected pool layout";
}

// Resolve a page URL's query into the selection the command builder opens on
// and render it. Mirrors the builder's initial state — URL param > recipe
// default — without the viewer's stored preferences, which a shared link must
// not depend on. `query` is a URLSearchParams.
//
// Returns { omni, selection, rendering, hwProfile, options } — `rendering` is
// the JSON API shape (renderCommand), or { command, env } for omni recipes;
// null when the selection can't be rendered.
export function requestedPoolPreset(recipe, hwId, variant, backend, pick, strategyName) {
  const preset = recipe.presets?.[pick];
  // A missing backend inherits the named preset. An explicit empty value selects Off.
  if ((!pick && backend == null) || (backend != null && !isAscendPoolOption(backend))) return null;
  if (pick && ((!preset?.pd_launch && !preset?.single_engine_pool) || (backend && preset.select.kv_offload !== backend))) return null;
  if (recipe.kv_offload_support?.[backend || preset?.select.kv_offload] === "unsupported") return null;
  const strategies = strategyName ? [strategyName] : preset ? [preset.strategy]
    : [...new Set(Object.values(recipe.presets || {}).map((p) => p.strategy))];
  const matches = strategies.flatMap((s) => matchingPoolPresets(recipe, hwId, s, variant, backend));
  if (pick) return matches.some((p) => p.key === pick) ? pick : null;
  return matches.length === 1 ? matches[0].key : null;
}

// A multi-node preset can imply a node count, but it must go through the
// same hardware and memory checks as an explicit node count.
export function presetNodeHint(recipe, hwId, variantKey, profile, strategies, preset) {
  const strategy = preset?.strategy;
  const deploy = strategies[strategy]?.deploy_type;
  if (!recipe.meta?.supported_variants?.[hwId] || preset?.hardware !== hwId
      || (deploy !== "single_node" && deploy !== "multi_node")
      || !isStrategySupportedOnHardware(recipe, strategy, profile, hwId)
      || !isStrategyReachable(recipe, strategy, deploy, profile.gpu_count, hwId)) return null;
  if (deploy === "multi_node") return isHardwareScalable(profile)
    ? Math.max(2, nodesForStrategy(recipe, strategy, profile.gpu_count, hwId)) : null;
  return fitsSingleNode(profile, recipe.variants[variantKey], hwId) ? 1 : null;
}

// Resolve and check a shared link once, before either the page or the API
// can render a command. Keep explicit invalid pairs intact for the error.
export function resolveLinkedSelection(recipe, query, strategies, profiles, checkpoint) {
  const requested = query.get("variant");
  const pick = query.get("preset");
  const initial = pickLinkedSelection(recipe, requested, query.get("hardware"), profiles, pick);
  const lists = recipe.meta?.supported_variants;
  if (!lists) return initial;
  const { hwId, variantKey } = initial;
  const allowed = lists[hwId];
  const variant = requested || variantKey;
  const reject = (code, message) => ({
    ...initial, error: { code, message, hardware: hwId, variant, supported_variants: allowed || [] },
  });
  if (checkpoint && recipe.variants?.[variant]?.model_id !== checkpoint) {
    return reject("checkpoint_mismatch", `Variant "${variant}" does not identify checkpoint ${checkpoint}.`);
  }
  if (!hwId) return reject("unsupported_variant", `No hardware supports variant "${variant}".`);
  if (!allowed) return initial;
  const reason = variantUnavailableReason(recipe, variant, hwId, profiles[hwId]);
  if (reason) return reject("unsupported_variant", reason);
  if (pick && pick !== BASELINE) {
    const preset = recipe.presets?.[pick];
    if (preset?.hardware !== hwId || (preset.variants?.length && !preset.variants.includes(variant))) {
      return reject("unsupported_preset", `Preset "${pick}" is unavailable for variant "${variant}" on ${hwId}.`);
    }
    const strategy = query.get("strategy");
    const nodes = strategy && strategy !== preset.strategy ? null
      : presetNodeHint(recipe, hwId, variantKey, profiles[hwId], strategies, preset);
    return { ...initial, preset, nodes };
  }
  return initial;
}

export function resolveSelection(recipe, query, strategies, taxonomy, { poolInputs, checkpoint } = {}) {
  const get = (k) => query.get(k);
  const linked = new Set(SELECTION_PARAMS.filter((k) => get(k) != null));
  const profiles = taxonomy.hardware_profiles || {};

  const reqHw = get("hardware");
  const reqProfile = Object.hasOwn(profiles, reqHw) ? profiles[reqHw] : null;
  const initial = resolveLinkedSelection(recipe, query, strategies, profiles, checkpoint);
  const { error } = initial;
  if (error) {
    const { hardware, variant, supported_variants } = error;
    return {
      error, rendering: null, hwProfile: profiles[hardware],
      selection: { hardware, variant, preset: get("preset"), adjusted: [] },
      options: { variants: supported_variants },
    };
  }
  const { hwId } = initial;
  let { variantKey } = initial;
  let variant = recipe.variants?.[variantKey] || {};
  const scoped = recipe.meta?.supported_variants?.[hwId];
  const hwProfile = profiles[hwId] || {};
  const scalable = isHardwareScalable(hwProfile);
  if (!get("variant") && !scalable && !fitsSingleNode(hwProfile, variant, hwId)) {
    const fitting = pickFittingVariant(recipe, hwProfile, hwId);
    if (fitting) { variantKey = fitting; variant = recipe.variants[fitting]; }
  }

  const declaredHw = recipe.meta?.hardware || {};
  const options = {
    hardware: listCompatibleHardware(profiles, variant, recipe, variantKey).filter((id) => !profiles[id]?.restricted || id in declaredHw),
    variants: scoped || Object.keys(recipe.variants || {}),
    strategies: effectiveCompatibleStrategies(recipe),
    features: Object.keys(recipe.features || {}).filter((f) => isFeatureAllowedForVariant(variant, f)),
    presets: Object.entries(recipe.presets || {}).filter(([, p]) => p.hardware === hwId
      && (!scoped || presetVariantKey(recipe, p, hwProfile, hwId))).map(([k]) => k),
  };

  const featureModeKeys = options.features.filter((k) => recipe.features[k]?.modes);
  const modes = {};
  for (const k of featureModeKeys) modes[k] = resolveModeKey(recipe.features[k], k, variant, variantKey, hwProfile, hwId, undefined);
  for (const pair of (get("fmode") || "").split(",")) {
    const [k, m] = pair.split(":");
    if (options.features.includes(k) && m && recipe.features?.[k]?.modes?.[m]) modes[k] = m;
  }
  const features = linked.has("features")
    ? get("features").split(",").filter((f) => options.features.includes(f))
    : defaultFeaturesFor(recipe, hwId, variantKey);
  const frontend = resolveFrontend(recipe, get("frontend") || undefined, taxonomy, variant);

  if ((recipe.meta?.tasks || []).includes("omni")) {
    const tasks = resolveOmniTasks(recipe);
    const task = tasks.find((t) => t.key === get("task")) || tasks.find((t) => t.id === get("task")) || tasks[0] || null;
    const { command, env } = resolveOmniCommand(recipe, variantKey, resolveOmniTaskForHardware(task, hwId), hwProfile, hwId);
    return {
      omni: true,
      selection: { hardware: hwId, variant: variantKey, task: task?.key ?? null },
      rendering: { hardware: hwId, variant: variantKey, task: task?.key ?? null, env, command },
      hwProfile,
      options: { ...options, strategies: [], tasks: tasks.map((t) => t.key) },
    };
  }

  // Nodes (per instance under Mooncake), as the builder's initial count.
  const perNode = hwProfile.gpu_count || 8;
  const supportsMultiNode = options.strategies.some((s) => s.startsWith("multi_node_") || s === "pd_cluster");
  let nodeCount = 1;
  if (supportsMultiNode && scalable) {
    const multi = needsMultiNode(recipe, strategies, hwProfile, variant, hwId);
    const n = parseIntParam(get("nodes")) ?? initial.nodes;
    if (n != null) {
      if (n === 1 && multi) nodeCount = 2;
      else if (n > 1 && multiNodeUnavailable(recipe, strategies, hwProfile, variant, hwId)) nodeCount = 1;
      else nodeCount = n >= 1 && n <= MAX_NODES ? n : 1;
    } else nodeCount = multi ? 2 : 1;
  }

  // Serving strategy: the linked one when this node count can run it here,
  // else the recommendation (same fallback as the Strategy row).
  const proposedPreset = get("preset");
  const proposed = recipe.presets?.[proposedPreset];
  const poolPick = requestedPoolPreset(recipe, hwId, variantKey, get("kv_offload"), proposedPreset, get("strategy"));
  const poolStrategy = recipe.presets?.[poolPick]?.strategy;
  if (poolStrategy && poolStrategy !== "pd_cluster" && !get("nodes")) nodeCount = 1;
  const offered = options.strategies.filter((s) => {
    if (s === "pd_cluster" && poolStrategy === s) return true;
    const d = strategies[s]?.deploy_type;
    if (!d || d === "kv_store_lb") return false;
    if (nodeCount === 1 && d === "multi_node") return false;
    if (nodeCount > 1 && d === "single_node") return false;
    return isStrategyReachable(recipe, s, d, perNode, hwId)
      && isStrategySupportedOnHardware(recipe, s, hwProfile, hwId);
  });
  const recommended = recommendStrategy(recipe, hwProfile, nodeCount);
  const reqStrategy = get("strategy") || poolStrategy || initial.preset?.strategy;
  const strategy = offered.includes(reqStrategy) ? reqStrategy
    : offered.includes(recommended) ? recommended
    : (offered[0] || recommended);
  if (scalable && strategy !== "pd_cluster") {
    const needed = nodesForStrategy(recipe, strategy, perNode, hwId);
    const presetNodes = Object.values(recipe.presets || {})
      .filter((p) => p.hardware === hwId)
      .flatMap((p) => [p.select?.nodes, ...presetPoints(p).map((pt) => pt.select?.nodes)])
      .filter((n) => Number.isInteger(n) && n > 2 && n <= MAX_NODES);
    const maxNeeded = Math.max(0, ...options.strategies.map((s) => nodesForStrategy(recipe, s, perNode, hwId)));
    const nodeOptions = new Set([1, 2, ...(maxNeeded > 2 && maxNeeded <= MAX_NODES ? [maxNeeded] : []), ...presetNodes]);
    if (needed > nodeCount && needed <= MAX_NODES) nodeCount = needed;
    else if (nodeCount > 2 && !nodeOptions.has(nodeCount)) nodeCount = Math.min(MAX_NODES, Math.max(2, needed));
  }

  // KV offload: a taxonomy option (Simple, LMCache) or a Mooncake kv_store id.
  // An option is resolved for this hardware first and gated as synthesis gates
  // it, so the selection never claims an option the command leaves out.
  const kvReq = get("kv_offload") || "";
  const kvOpt = resolveKvOffloadOption(taxonomy.kv_offload?.[kvReq], hwProfile, hwId);
  const kvAllowedByStrategy = strategyAllowsKvOffload(strategies[strategy]);
  let kvOffload = "";
  if (hwProfile.generation !== "xpu" && kvReq) {
    if (kvOpt) {
      if ((!isAscendPoolOption(kvReq) || poolStrategy === strategy)
        && isKvOffloadAllowedForStrategy(kvOpt, strategy, strategies[strategy])
        && isKvOffloadSupportedForRecipe(kvOpt, kvReq, recipe)
        && isKvOffloadBrandSupported(kvOpt, hwProfile, hwId)
        && isKvOffloadInstallable(kvOpt, recipe, variant, hwProfile, hwId)) kvOffload = kvReq;
    } else if (strategies[kvReq]?.deploy_type === "kv_store_lb" && scalable && kvAllowedByStrategy
      && isKvStoreBrandSupported(hwProfile) && recipe.kv_cache_strategy_hardware?.[kvReq]?.[hwId] !== "unsupported") {
      kvOffload = kvReq;
    }
  }
  const kvInstances = parseIntParam(get("kv_instances"));

  const presetPick = poolStrategy === strategy && poolPick ? poolPick
    : proposed?.pd_launch || proposed?.single_engine_pool ? BASELINE : proposedPreset || undefined;
  const pointPick = get("point") || undefined;

  // PD pools: per-role nodes and parallelism, defaults read off the recipe
  // with the pd_cluster preset in effect mounted.
  let pdNodes = null;
  let sharedNode = false;
  let selectedDeviceRoles;
  let fixedRoleModes = {};
  let pcpDeployment = null;
  let instanceTransfer = null;
  let fixedTransfer = null;
  let layoutRouters;
  let decodeOptions;
  if (strategy === "pd_cluster") {
    const pdPresetKey = resolvePresetKey(recipe, hwId, strategy, presetPick ?? null, variantKey);
    const eff = effectivePdPreset(recipe.presets?.[pdPresetKey], pointPick, recipe, strategies.pd_cluster, hwProfile, hwId);
    fixedTransfer = fixedAscendTransfer(eff, hwProfile, get("pd_router"));
    const pdRecipe = withPreset(recipe, pdPresetKey, hwId, strategy, { variantKey, effectivePreset: eff });
    sharedNode = eff?.shared_node === true;
    selectedDeviceRoles = ["prefill", "decode"].filter((r) => eff?.roles?.[r]?.devices != null);
    if (sharedNode) nodeCount = 1;
    if (!eff?.pd_launch) {
      pcpDeployment = pdPcpDeployment(pdRecipe, hwProfile, hwId, eff?.select);
      instanceTransfer = pdInstanceTransfer(eff?.roles);
      layoutRouters = pdLayoutRouters(pdRecipe, hwProfile, hwId, eff?.select, fixedTransfer ?? pcpDeployment ?? instanceTransfer);
      fixedRoleModes = Object.fromEntries(["prefill", "decode"].map((r) => [r, fixedPdRoleMode(pdRecipe, r, hwProfile, hwId)]));
    }
    const poolModes = pdPoolModes(recipe);
    const role = (r) => {
      const devices = eff?.roles?.[r]?.devices;
      const devicesPerNode = sharedNode ? perNode / 2 : devices?.length ?? perNode;
      const available = poolModes.filter((m) => isStrategyReachable(recipe, m, sharedNode ? "single_node" : "multi_node", devicesPerNode, hwId));
      const defPar = pdRoleParallelism(pdRecipe, strategies.pd_cluster, r, hwProfile, hwId);
      const reqPar = get(`${r}_mode`);
      const par0 = reqPar && poolModes.includes(reqPar) ? reqPar : (poolModes.includes(defPar) ? defPar : poolModes[0]);
      const fallback = (sharedNode || selectedDeviceRoles.length) && available.includes(defPar) ? defPar : (available[0] || "tp");
      const parallelism = fixedRoleModes[r] || (r === "prefill" && pcpDeployment?.prefillMode)
        || (available.includes(par0) ? par0 : fallback);
      const reqNodes = parseIntParam(get(`${r}_nodes`));
      const nodes0 = reqNodes > 0 ? Math.min(MAX_NODES, reqNodes) : pdPoolDefaultNodes(pdRecipe, r, hwProfile, hwId, variant, devices);
      const nodesFor = (mode) => sharedNode ? 1 : Math.max(nodes0, nodesForStrategy(recipe, mode, devicesPerNode, hwId));
      if (r === "decode" && pcpDeployment?.router === "ascend") {
        decodeOptions = { modes: fixedRoleModes.decode ? [fixedRoleModes.decode] : available, defaultMode: defPar, nodesFor };
      }
      const rank = parseIntParam(get(`${r}_rank`));
      const count = eff?.roles?.[r]?.instances?.length;
      const instance = pdInstanceIndex(get(`${r}_instance`), count);
      return { nodes: nodesFor(parallelism), rank: !sharedNode && rank != null && rank >= 0 ? rank : 0, parallelism,
        ...(instance !== undefined && { instance }) };
    };
    pdNodes = { prefill: role("prefill"), decode: role("decode") };
  }

  const advancedById = Object.fromEntries([...ADVANCED_OPTIONS, ...(recipe.advanced_options || [])].map((o) => [o.id, o]));
  const advanced = (get("advanced") || "").split(",").filter((id) => advancedById[id]);
  const pdRouter = ["dynamo", "smg", "ascend", "motor"].includes(get("pd_router")) ? get("pd_router") : "vllm";
  const pdConnector = strategies.pd_cluster?.connectors?.[get("pd_connector")] ? get("pd_connector") : null;
  const dcp = parseIntParam(get("dcp"));

  // Requested values the selection couldn't honor, so a reader of the
  // rendering knows it isn't what they asked for.
  const adjusted = [];
  const note = (param, requested, used, reason) => {
    if (requested != null && requested !== "" && String(requested) !== String(used)) adjusted.push({ param, requested, used, reason });
  };
  note("variant", get("variant"), variantKey, "not a variant of this recipe, or doesn't fit this hardware");
  const runsOnReqHw = reqProfile && Object.keys(recipe.variants || {}).find((k) =>
    isPrecisionCompatible(reqProfile, recipe.variants[k]) && isVariantHardwareSupported(recipe.variants[k], reqHw, reqProfile));
  note("hardware", reqHw, hwId, !reqProfile ? "an unknown hardware id"
    : !runsOnReqHw && isUncoveredHardware(recipe, reqProfile, reqHw)
      ? "not covered by this recipe: no variant lists it, so whether it works isn't known here"
    : `not available for variant \`${variantKey}\`${runsOnReqHw && runsOnReqHw !== variantKey && isHardwareSupported(recipe, reqHw) ? ` (variant \`${runsOnReqHw}\` runs on it)` : ""}`);
  note("strategy", reqStrategy, strategy, strategies[reqStrategy]?.deploy_type === "multi_node" && nodeCount === 1
    ? "multi-node — add `nodes=2` (or more)"
    : "not offered for this hardware and node count");
  if (strategies[strategy]?.deploy_type === "multi_node") note("nodes", get("nodes"), nodeCount, "not a node count this hardware offers");
  const applied = {};
  const rendering = renderCommand(
    recipe, variantKey, strategy, hwId, nodeCount, features, strategies, taxonomy, pdNodes,
    kvOffload || null, presetPick, pointPick, false,
    {
      modes,
      advancedArgs: advanced.flatMap((id) => advancedById[id].args || []),
      kvInstances: { count: kvInstances >= 1 && kvInstances <= 16 ? kvInstances : undefined, current: Math.max(0, parseIntParam(get("kv_instance")) ?? 0) },
      frontend,
      pdRouter: layoutRouters && !layoutRouters.includes(pdRouter) ? layoutRouters[0] : pdRouter,
      pdTransport: recipe.model?.smg_grpc && get("pd_transport") === "grpc" ? "grpc" : "http",
      dcp: dcp >= 1 ? dcp : null,
      pdConnector: fixedTransfer?.connector ?? pcpDeployment?.connector ?? instanceTransfer?.connector ?? pdConnector,
      decodeOptions,
      poolInputs: get("pool_mode") ? { ...poolInputs, pool_mode: get("pool_mode") } : poolInputs,
      linked,
      out: applied,
    },
  );
  if (initial.preset) note("preset", proposedPreset, rendering?.preset ?? null, "not applicable to the selected strategy or node count");
  if (applied.pdNodes) {
    pdNodes = applied.pdNodes;
    if (rendering?.pd_launch) {
      for (const role of ["prefill", "decode"]) {
        const { nodes, parallelism, rank } = pdNodes[role];
        note(`${role}_nodes`, get(`${role}_nodes`), nodes, "fixed by the pool preset");
        note(`${role}_mode`, get(`${role}_mode`), parallelism, "fixed by the pool preset");
        note(`${role}_rank`, get(`${role}_rank`), rank, `the ${role} host rank must be an integer from 0 to ${nodes - 1}`);
      }
    } else {
      if (applied.decodeModeReason) note("decode_mode", get("decode_mode"), pdNodes.decode.parallelism, applied.decodeModeReason);
      for (const role of Object.keys(applied.restoredNodes)) {
        note(`${role}_nodes`, get(`${role}_nodes`), pdNodes[role].nodes, "incompatible with the declared parallel layout");
      }
    }
  }
  for (const role of ["prefill", "decode"]) {
    const group = rendering?.[role];
    const instance = pdNodes?.[role]?.instance ?? null;
    note(`${role}_instance`, get(`${role}_instance`), instance,
      !pdNodes ? "only available with `strategy=pd_cluster`"
        : instance == null ? `only available when the preset declares ${role} instances` : "outside the preset's instance list");
    if (pdNodes && !sharedNode && !rendering?.pd_launch && group?.currentNode != null) {
      pdNodes[role].rank = group.currentNode;
      note(`${role}_rank`, get(`${role}_rank`), group.currentNode,
        applied.restoredNodes?.[role] ? "outside the restored node count"
          : group.instances ? "outside the selected instance's node ranks" : `outside the ${role} pool's node ranks`);
    }
  }
  if (sharedNode) {
    const reason = "incompatible with the preset's single shared node";
    note("nodes", get("nodes"), 1, reason);
    for (const role of ["prefill", "decode"]) {
      note(`${role}_nodes`, get(`${role}_nodes`), 1, reason);
      note(`${role}_rank`, get(`${role}_rank`), 0, reason);
      if (role !== "decode" || !applied.decodeModeReason) {
        note(`${role}_mode`, get(`${role}_mode`), pdNodes[role].parallelism, "not supported by the selected shared-node layout");
      }
    }
  } else if (pdNodes && !rendering?.pd_launch) {
    if (pcpDeployment) note("prefill_mode", get("prefill_mode"), pdNodes.prefill.parallelism, "not supported by the selected Prefill layout");
    for (const role of ["prefill", "decode"]) {
      const usesDevices = selectedDeviceRoles.includes(role);
      const requested = get(`${role}_nodes`);
      if (!applied.restoredNodes?.[role]) {
        note(`${role}_nodes`, requested, pdNodes[role].nodes, pdNodeCountReason(requested, pdNodes[role].nodes, usesDevices));
      }
      if (fixedRoleModes[role] && !(role === "prefill" && pcpDeployment)) {
        note(`${role}_mode`, get(`${role}_mode`), fixedRoleModes[role], "fixed by the selected DP topology");
      } else if (usesDevices && !pcpDeployment) {
        note(`${role}_mode`, get(`${role}_mode`), pdNodes[role].parallelism, "not supported by the selected devices per node");
      }
    }
  }
  note("kv_offload", kvReq || applied.unavailableKvOffload, applied.kvOffload || "off", pcpDeployment
    ? (pcpDeployment.router === "ascend" ? "unavailable with the preset's Ascend PCP transfer configuration" : "not yet validated with native PCP and NIXL")
    : "not available for this hardware and strategy");
  note("frontend", get("frontend"), applied.frontend ?? frontend, "not supported by this recipe or variant");
  if (strategy === "pd_cluster" && rendering) note("pd_router", get("pd_router"), applied.pdRouter,
    rendering.router_unavailable_reason || (instanceTransfer ? "incompatible with the selected instance layout" : pcpDeployment
      ? "incompatible with the selected PCP deployment" : layoutRouters && !layoutRouters.includes(pdRouter)
        ? "incompatible with the selected DP topology" : "not available for this hardware or configuration"));
  if (rendering?.pd_launch) {
    note("nodes", get("nodes"), applied.nodeCount, "physical hosts declared by the pool preset");
    note("pd_connector", get("pd_connector"), applied.pdConnector, "fixed by the pool preset");
    note("dcp", get("dcp"), rendering.decode.dcp ?? 1, "fixed by the pool preset");
  } else if (pcpDeployment || instanceTransfer) {
    note("pd_connector", get("pd_connector"), applied.pdConnector,
      instanceTransfer ? "incompatible with the selected instance layout" : "incompatible with the selected PCP deployment");
  } else if (fixedTransfer) {
    note("pd_connector", get("pd_connector"), applied.pdConnector, "fixed by the Ascend PD preset");
  } else if (get("pd_connector") === "mooncake_ascend") {
    note("pd_connector", "mooncake_ascend", applied.pdConnector, "requires an active Ascend PD preset and compatible router");
  }
  note("pool_mode", get("pool_mode"), rendering?.pd_launch?.pool_mode, "requires a compatible Memcache pool preset");
  note("features", get("features"), (applied.features ?? features).join(",") || "none", "not fully supported by this recipe or variant");
  return {
    omni: false,
    selection: {
      // As rendered: a preset's `select` may have changed what the URL asked.
      hardware: hwId, variant: variantKey, strategy, nodes: applied.nodeCount ?? nodeCount,
      features: applied.features ?? features, modes: applied.modes ?? modes, advanced,
      frontend: applied.frontend ?? frontend, kv_offload: applied.kvOffload || null, pd: pdNodes,
      ...(rendering?.pd_launch?.pool_mode && { pool_mode: rendering.pd_launch.pool_mode }),
      pd_router: strategy === "pd_cluster" ? applied.pdRouter ?? pdRouter : undefined,
      preset: rendering?.preset ?? null, point: rendering?.preset_point ?? null,
      adjusted,
    },
    rendering,
    hwProfile,
    options,
  };
}
