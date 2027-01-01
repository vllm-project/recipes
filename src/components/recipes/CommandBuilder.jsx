"use client";

import { Component, useState, useMemo, useCallback, useEffect, useId, useRef } from "react";
import { AscendMountConflictError } from "@/lib/ascend-docker";
import { createPortal } from "react-dom";
import { track } from "@vercel/analytics";
import { useSearchParams } from "next/navigation";
import { changesPoolSelection, replaceQuery } from "@/lib/url-state";
import { Copy, Check, Terminal, Gauge, Sparkles, ChevronDown, Package, Info, Zap, Globe, Wrench, Brain, ExternalLink } from "lucide-react";
import { groupGpuCounts } from "@/lib/gpu-counts";
import { checkpointLink } from "@/lib/checkpoint-link";
import { brandsLabel, hiddenTwinVariants, variantDisplay, isUncoveredHardware, recipeCoverage, uncoveredHardwareReason } from "@/lib/recipe-coverage";
import { formatInstanceTopology } from "@/lib/instance-topology";
import { HuggingFaceIcon, ModelScopeIcon } from "@/components/icons/PlatformLogos";
import { hubPipInstall, maxVersion, resolveInstall, nvidiaNightlyPipInstall, isFeatureAllowedForVariant, restoreVariantDefaults, FEATURE_MUTEX, hardwareInstall, hwPipOverride, multiNodeFloor, resolveCommand, recommendStrategy, isPrecisionCompatible, acceleratorUnit, isHardwareSupported, isVariantHardwareSupported, fitsSingleNode, isHardwareScalable, isKvStoreBrandSupported, variantRunsOnHardware, variantVramMinimumGb, variantUnavailableReason, pickFittingVariant, pickLinkedVariant, presetVariantKey, nodeCountForSelectionChange, nodeCountForStrategyPick, pickDefaultHardware, resolveSingleNodeTp, lastIntFlag, computeDockerMeta, dockerMetaForDevices, cu129DockerImage, LAST_CU129_RELEASE, buildDockerRun, effectivePdPreset, resolveOmniCommand, pdPoolModes, pdPcpDeployment, pdLayoutRouters, pdPoolDefaultNodes, fixedPdRoleMode, pdRoleParallelism, defaultModeFor, isModeSupported, isModeAllowedForVariant, resolveModeKey, isFeatureAllowedForStrategy, isFeatureSupportedOnHardware, isKvOffloadAllowedForStrategy, isKvOffloadSupportedForRecipe, isKvOffloadBrandSupported, isKvOffloadInstallable, isPipInstallAvailable, kvOffloadInstallSteps, resolveKvOffloadOption, strategyAllowsKvOffload, MAX_NODES, nodesForStrategy, isStrategyReachable, isStrategySupportedOnHardware, effectiveCompatibleStrategies, needsMultiNode, multiNodeUnavailable, resolveFrontend, isFrontendSupported, isDynamoSupportedOnHardware, smgUnsupportedReason, pdConnectorUnavailableReason, ascendPdUnavailableReason } from "@/lib/command-synthesis";
import { envToExports } from "@/lib/env-format";
import { resolveOmniTasks, resolveOmniTaskForHardware } from "@/lib/omni-tasks";
import { effectivePreset, isAscendPoolOption, matchingPoolPresets, matchingPresets, poolPresetForSelection, presetPoints, presetSelect, resolvePresetKey, strategySelectionUpdate, withPreset } from "@/lib/recipe-presets";
import { applyBuilderQueryUpdates, pdInstanceIndex } from "@/lib/selection-params";
import { pdInstanceTransfer, pdNodeHost } from "@/lib/pd-instances";
import { presetNodeHint, requestedPoolPreset, resolveLinkedSelection, resolveSelection } from "@/lib/recipe-render";
import { copySelectionMarkdown, selectionUrls } from "@/lib/recipe-markdown";
import { poolClients, resolveClientModelId, resolveClientTarget } from "@/lib/recipe-clients";
import { poolConfigView, poolProcessDescription, poolStageTabs } from "@/lib/pool-stage-view";
import { attachPoolContainers } from "@/lib/ascend-pool-launch";
import { selectPdDecode, stepPdNodes } from "@/lib/pd-decode-selection";
import ShellCode from "@/components/recipes/ShellCode";
import { publishSelection, onPresetRequest } from "@/lib/selection-store";
import { holdInPlace } from "@/lib/hold-in-place";
import { whenMatches } from "@/lib/recipe-context";
import { ADVANCED_OPTIONS } from "@/lib/advanced-options";
import { TooltipProvider, InfoTip } from "@/components/ui/tooltip";
import { detectPlaceholdersAll, substitute, substituteEnv, loadEndpoints, saveEndpoint, clearEndpoints } from "@/lib/cluster-endpoints";
import { resolveClientCommands } from "@/lib/client-commands";

// Tuning guidance for a feature's sub-mode, shown under the Features row while
// that mode is the active one. Keyed [feature][mode] and kept here rather than
// in the recipe YAMLs: it describes the *method*, not any one checkpoint, so
// every recipe offering the method would otherwise repeat the same paragraph.
const FEATURE_MODE_NOTES = {
  spec_decoding: {
    dspark:
      "Draft sampling: greedy at temperature 0. For chat at temperature 0.6–1.0, "
      + "probabilistic usually accepts more tokens, at the cost of a little more VRAM.",
  },
};

// Advanced tuning presets — optional tunable flags the user can opt into.
// (vLLM defaults like chunked prefill, prefix caching, CUDA graphs, async
// scheduling are already on — no need to surface them here.)
// `gatedBy(recipe, activeStrategy)` hides an option when the recipe or current
// strategy can't support it. This keeps casual users from selecting invalid
// combos (e.g. EP on a dense model) while still exposing parallelism knobs.
import { kvOffloadPreference, loadPreferences, savePreference, loadRecipeState, restorePoolPreference, saveRecipeState } from "@/lib/preferences";

function CopyButton({ text, className = "", onCopy }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(text);
    onCopy?.();
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }, [text, onCopy]);
  return (
    <button
      onClick={handleCopy}
      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${copied
          ? "bg-green-500/20 text-green-600 dark:text-green-400"
          : "bg-foreground/10 text-foreground/60 hover:bg-foreground/15 hover:text-foreground/90"
        } ${className}`}
    >
      {copied ? <><Check size={12} /> Copied</> : <><Copy size={12} /> Copy</>}
    </button>
  );
}

function PopoverButton({ label, code, icon: Icon, disabled, disabledNote }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [rect, setRect] = useState(null);
  const btnRef = useRef(null);

  // When the popover opens, measure the button position so we can place the
  // popover at a fixed viewport coordinate — the parent command card uses
  // `overflow-hidden` for rounded-corner clipping, which would otherwise
  // crop an absolute-positioned popover.
  useEffect(() => {
    if (!open) return;
    const update = () => {
      if (btnRef.current) setRect(btnRef.current.getBoundingClientRect());
    };
    update();
    const onKey = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Disabled rendering (e.g. cURL/Bench on a tab clients don't connect to):
  // the button stays visible so the reader learns WHERE these actions live
  // instead of watching them vanish; the tooltip names the right tab.
  // (After the hooks above — `disabled` flips as the user switches tabs, and
  // an earlier return would change the hook order between renders.)
  if (disabled || !code) {
    const note = disabled ? disabledNote : `No ${label} example is available for this configuration.`;
    const chip = (
      <span
        tabIndex={0}
        aria-disabled
        aria-label={note || label}
        className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-foreground/5 text-[var(--command-fg)]/25 cursor-not-allowed select-none"
      >
        <Icon size={11} />
        {label}
      </span>
    );
    return note ? <InfoTip content={note}>{chip}</InfoTip> : chip;
  }

  const popover = open && rect && typeof document !== "undefined" ? createPortal(
    <>
      <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
      <div
        className="fixed z-50 w-[440px] max-w-[90vw] rounded-xl border border-border bg-card shadow-xl overflow-hidden"
        style={{ top: rect.bottom + 8, left: Math.max(8, rect.right - 440) }}
      >
        <div className="flex items-center justify-between px-3 py-2 border-b border-border bg-muted/30">
          <span className="text-xs font-semibold flex items-center gap-1.5">
            <Icon size={12} /> {label}
          </span>
          <button
            onClick={handleCopy}
            className={`text-[11px] flex items-center gap-1 px-2 py-0.5 rounded transition-colors ${copied ? "text-green-600 dark:text-green-400" : "text-muted-foreground hover:text-foreground"
              }`}
          >
            {copied ? <><Check size={10} /> Copied</> : <><Copy size={10} /> Copy</>}
          </button>
        </div>
        <pre className="px-3 py-2.5 text-xs font-mono leading-relaxed whitespace-pre overflow-x-auto bg-[var(--code-block-bg)] text-[var(--code-block-fg)]">
          <ShellCode>{code}</ShellCode>
        </pre>
      </div>
    </>,
    document.body
  ) : null;

  return (
    <>
      <button
        ref={btnRef}
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="dialog"
        className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-foreground/5 text-foreground/60 hover:bg-foreground/10 hover:text-foreground/90 transition-colors"
      >
        <Icon size={11} />
        {label}
      </button>
      {popover}
    </>
  );
}

// Same shell as PopoverButton (portal + click-outside + Escape), but the body
// is a form for editing $VAR / NODE_N substitutions. Lives on each command
// block header next to cURL/Bench so the user finds it where they realize
// "this curl is hitting localhost — I need to point it elsewhere."
function EndpointsPopoverButton({ clientHostKey, clientPortKey, clientPortHint, placeholders, endpoints, onChange, onReset, poolLayout, onApplyBindings }) {
  const [open, setOpen] = useState(false);
  const [bindingError, setBindingError] = useState("");
  const [rect, setRect] = useState(null);
  const btnRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    const update = () => {
      if (btnRef.current) setRect(btnRef.current.getBoundingClientRect());
    };
    update();
    const onKey = (e) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const clientHostHint = "localhost";

  const extras = placeholders.filter(
    (p) => !(p.kind === "var" && (p.name === clientHostKey || p.name === clientPortKey)),
  );
  const filledCount = Object.values(endpoints).filter(Boolean).length;
  const roomBelow = rect && window.innerHeight - rect.bottom;
  const openAbove = poolLayout && rect && rect.top > roomBelow;

  const popover = open && rect && typeof document !== "undefined" ? createPortal(
    <>
      <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
      <div
        className="fixed z-50 flex flex-col w-[480px] max-w-[92vw] rounded-xl border border-border bg-card shadow-xl overflow-hidden"
        style={{
          ...(openAbove ? { bottom: window.innerHeight - rect.top + 8 } : { top: rect.bottom + 8 }),
          ...(poolLayout && { maxHeight: Math.max(0, (openAbove ? rect.top : roomBelow) - 16) }),
          left: Math.max(8, rect.right - 480),
        }}
      >
        <div className="flex shrink-0 items-center justify-between px-3 py-2 border-b border-border bg-muted/30">
          <span className="text-xs font-semibold flex items-center gap-1.5">
            <Globe size={12} /> Cluster env
          </span>
          {filledCount > 0 && (
            <button
              type="button"
              onClick={() => { onReset(); if (poolLayout) setOpen(false); }}
              className="text-[11px] text-muted-foreground hover:text-foreground transition-colors"
            >
              Clear all
            </button>
          )}
        </div>
        <div className="px-3 py-3 space-y-3 max-h-[60vh] overflow-y-auto">
          {poolLayout ? <form className="space-y-3" onSubmit={(event) => {
            event.preventDefault();
            const error = onApplyBindings(Object.fromEntries(new FormData(event.currentTarget)));
            setBindingError(error || "");
            if (!error) setOpen(false);
          }}>
            <p className="text-[11px] text-muted-foreground">Optional values for this deployment. Leave a field empty to use its shell variable.</p>
            {(poolLayout.hosts ?? ["engine"]).map((host) => (
              <fieldset key={host} className="space-y-1">
                <legend className="mb-1 text-xs font-semibold">{host}</legend>
                {poolLayout.inputs.filter((field) => field.host === host).map((field) => (
                  <EndpointInput key={field.key} name={field.key} label={field.label} hint={"$" + field.variable}
                    defaultValue={endpoints[field.key] || ""} />
                ))}
              </fieldset>
            ))}
            {bindingError && <p role="alert" className="text-xs text-amber-600">{bindingError}</p>}
            <button type="submit" className="rounded bg-muted px-3 py-1 text-xs font-medium">Apply</button>
          </form> : <>
          <div className="text-[11px] text-muted-foreground leading-snug">
            Saved in your browser and used in commands, env exports, cURL, and Bench. Leave the port empty to use {clientPortHint}.
          </div>
          <div>
            <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-widest mb-1.5">
              Curl / bench target
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <EndpointInput
                label={`$${clientHostKey}`}
                hint={clientHostHint}
                value={endpoints[clientHostKey] || ""}
                onChange={(v) => onChange(clientHostKey, v)}
              />
              <EndpointInput
                label={`$${clientPortKey}`}
                hint={clientPortHint}
                value={endpoints[clientPortKey] || ""}
                onChange={(v) => onChange(clientPortKey, v)}
              />
            </div>
          </div>
          {extras.length > 0 && (
            <div>
              <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-widest mb-1.5">
                Placeholders in current commands
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {extras.map((p) => (
                  <EndpointInput
                    key={`${p.kind}:${p.name}`}
                    label={p.label}
                    hint={endpointHintFor(p.name)}
                    value={endpoints[p.name] || ""}
                    onChange={(v) => onChange(p.name, v)}
                  />
                ))}
              </div>
              {extras.some((p) => p.name === "IFACE_NAME") && (
                <div className="mt-2 text-[11px] text-muted-foreground leading-snug">
                  Tip: find your inter-node fabric NIC with{" "}
                  <code className="font-mono text-[10px] px-1 py-px rounded bg-foreground/5">
                    ip -o -4 route show to default | awk '{"{print $5; exit}"}'
                  </code>
                  . On HPC clusters, verify against{" "}
                  <code className="font-mono text-[10px] px-1 py-px rounded bg-foreground/5">ibstat</code>
                  {" "}/{" "}
                  <code className="font-mono text-[10px] px-1 py-px rounded bg-foreground/5">ibv_devinfo</code>
                  {" "}— the default route is often the slow management NIC, not the RDMA fabric.
                </div>
              )}
              {extras.some((p) => p.name === "HEAD_IP") && (
                <div className="mt-2 text-[11px] text-muted-foreground leading-snug">
                  Tip: on the rank-0 node, read its IP on that NIC with{" "}
                  <code className="font-mono text-[10px] px-1 py-px rounded bg-foreground/5">
                    ip -o -4 addr show $IFACE_NAME | awk '{"{print $4; exit}"}' | cut -d/ -f1
                  </code>
                  {" "}— make sure every other rank can reach it on that interface.
                </div>
              )}
            </div>
          )}
          </>}
        </div>
      </div>
    </>,
    document.body,
  ) : null;

  return (
    <>
      <button
        ref={btnRef}
        onClick={() => { setBindingError(""); setOpen(!open); }}
        aria-expanded={open}
        aria-haspopup="dialog"
        title="Cluster env"
        className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium transition-colors ${
          filledCount > 0
            ? "bg-vllm-blue/10 text-vllm-blue hover:bg-vllm-blue/15"
            : "bg-foreground/5 text-foreground/60 hover:bg-foreground/10 hover:text-foreground/90"
        }`}
      >
        <Globe size={11} />
        Env
        {filledCount > 0 && (
          <span className="text-[10px] font-mono tabular-nums opacity-80">{filledCount}</span>
        )}
      </button>
      {popover}
    </>
  );
}

// Framework-level background for the merged Mooncake pill (tooltip + the text
// under the KV Offload row while Mooncake is active). Topology-specific
// wording (embedded vs standalone-store) lives on the Store Topology row.
const MOONCAKE_BACKGROUND =
  "Mooncake is a distributed KV cache layer for LLM serving: vLLM instances share prefix KV blocks through a CPU-DRAM pool coordinated by a lightweight master; at 2+ instances a cache-aware router sends prefix-matched requests to the instance already holding them. Pick the store topology below.";
const MOONCAKE_DOCS_URL =
  "https://docs.vllm.ai/en/stable/features/mooncake_store_connector_usage";
// Where the merged Mooncake pill sorts among taxonomy.kv_offload options
// (their `order` fields are chosen around this): Off · Simple(1) ·
// Offloading(2) · Mooncake(3) · LMCache(4) · IAXL(5).
const MOONCAKE_PILL_ORDER = 3;

function hardwareSelectorLabel(selector, profiles) {
  if (selector.startsWith("arch:")) return `${selector.slice(5).toUpperCase()} GPUs`;
  return profiles?.[selector]?.display_name || selector;
}

// Docker commands are assembled inside the individual command blocks. Keep
// the configuration controls available if a selection has conflicting mounts.
class AscendCommandBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    if (!(error instanceof AscendMountConflictError)) throw error;
    return { error };
  }

  componentDidUpdate(previous, previousState) {
    if (previousState.error && previous.selection !== this.props.selection) this.setState({ error: null });
  }

  render() {
    return this.state.error
      ? <p role="alert" className="px-4 py-5 text-sm text-amber-600">{this.state.error.message}</p>
      : this.props.children;
  }
}

export function CommandBuilder(props) {
  const searchParams = useSearchParams();
  const { recipe, strategies, taxonomy } = props;
  const initial = useMemo(() => resolveLinkedSelection(recipe, searchParams, strategies, taxonomy.hardware_profiles),
    [recipe, searchParams, strategies, taxonomy]);
  if (initial.error) return <UnsupportedSelection recipe={recipe} error={initial.error} />;
  return <Builder {...props} initial={initial} searchParams={searchParams} />;
}

function UnsupportedSelection({ recipe, error }) {
  useEffect(() => { publishSelection(null); }, []);
  return (
    <div className="rounded-xl border border-border p-4 text-sm space-y-3">
      <p role="alert">{error.message}</p>
      {error.supported_variants.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          Choose a variant for {error.hardware}
          {error.supported_variants.map((key) => (
            <a key={key} href={`?${new URLSearchParams({ hardware: error.hardware, variant: key })}#recipe-builder`}
              className="rounded-lg border border-border px-2.5 py-1.5 text-xs font-semibold hover:border-vllm-blue">
              {recipe.variants[key]?.label || key}
            </a>
          ))}
        </div>
      )}
      <a href={`/${recipe.hf_id}#recipe-builder`} className="inline-block text-xs text-vllm-blue hover:underline">
        Open the recipe defaults
      </a>
    </div>
  );
}

function Builder({ recipe, strategies, taxonomy, initial, searchParams, contextNotes = [] }) {

  // ── Omni tasks ── resolved from the recipe (catalog lookup); declared up here
  // because both the omni and non-omni return paths reference these hooks.
  const omniTasks = useMemo(() => resolveOmniTasks(recipe), [recipe]);

  // ── State ──
  const variantChosen = useRef(Boolean(searchParams.get("variant")));
  const requestedHwId = searchParams.get("hardware");
  const [variant, setVariant] = useState(initial.variantKey);
  const [hwId, setHwId] = useState(initial.hwId);
  const scopedVariants = recipe.meta?.supported_variants?.[hwId];
  // The requested frontend; `effectiveFrontend` resolves it against the
  // current variant, whose `supported_frontends` may change the fallback.
  const [frontend, setFrontend] = useState(() => searchParams.get("frontend") || undefined);

  // Active omni task — drives the `vllm serve --omni` model_id swap (Wan2.2's
  // T2V/I2V/TI2V) and the cURL endpoint/body shown in the Try-it popover.
  const [omniTask, setOmniTask] = useState(() => {
    const fromUrl = searchParams.get("task");
    if (fromUrl) {
      const exact = omniTasks.find((t) => t.key === fromUrl);
      if (exact) return exact.key;
      // Preserve old `?task=<catalog-id>` links after a recipe introduces
      // distinct selector keys for several presets sharing the same task id.
      const legacy = omniTasks.find((t) => t.id === fromUrl);
      if (legacy) return legacy.key;
    }
    return omniTasks[0]?.key || "";
  });

  const linkedPool = requestedPoolPreset(recipe, hwId, variant, searchParams.get("kv_offload"), searchParams.get("preset"), searchParams.get("strategy"));
  const hwIdRef = useRef(hwId);
  hwIdRef.current = hwId;

  // The query the mount's restore settles on, written by the effect after the
  // pendingQs reset below (effects run in declaration order on mount).
  const restoredQs = useRef(null);

  // After mount: restore preferences from localStorage in two scopes.
  // URL params always win (explicit > stored).
  //   1. Global (hardware): tracks the user's physical setup, shared across
  //      every recipe. NVIDIA-only — AMD is opt-in per session and H200
  //      stays canonical on first load.
  //   2. Per-recipe (strategy / nodes / features): keyed by hf_id, so each
  //      recipe remembers its own choices independently. Picking TP on
  //      V4-Flash doesn't make V4-Pro default to TP — Pro keeps whatever
  //      was last picked there (or its YAML default if untouched).
  useEffect(() => {
    const prefs = loadPreferences();
    let restoredFitsHw = null;
    let restoredVariant = variant;
    // Everything this mount changes away from what the URL says goes back into
    // the URL in one replace at the end, so the address bar reproduces the
    // page: a link copied from it (and its `.md` twin an agent reads) renders
    // the command the reader sees. Restored choices are written the way their
    // pill handlers write them; values derived from them (a variant that fits,
    // an auto-bumped node count) follow from the URL alone and stay out.
    const sp = new URLSearchParams(searchParams.toString());
    const setParam = (key, value) => (value ? sp.set(key, value) : sp.delete(key));
    // Variant restrictions beat an incompatible hardware query parameter.
    if (requestedHwId && requestedHwId !== hwId) setParam("hardware", hwId);
    const linkedPreset = initial.preset;
    // Baseline removes the preset, so pin the pair a preset-only link chose.
    if (linkedPreset) {
      setParam("hardware", hwId);
      setParam("variant", variant);
    }
    if (!requestedHwId && !linkedPreset && prefs.hardware && Object.hasOwn(taxonomy.hardware_profiles, prefs.hardware)) {
      const prefProfile = taxonomy.hardware_profiles?.[prefs.hardware];
      const scopedPreference = scopedVariants || recipe.meta?.supported_variants?.[prefs.hardware];
      const candidate = scopedPreference && !variantChosen.current
        ? pickLinkedVariant(recipe, null, prefs.hardware, taxonomy.hardware_profiles) : variant;
      const v = recipe.variants?.[candidate] || recipe.variants?.default || {};
      // Mirror the picker filter: a `restricted` profile (DGX Station, TPU)
      // only applies to recipes that explicitly declare it in `meta.hardware`.
      // Without this, selecting DGX on one recipe would leak into the global
      // preference and leave every other recipe with no rendered pill selected.
      const declaredHere = prefs.hardware in (recipe.meta?.hardware || {});
      const restrictedElsewhere = prefProfile?.restricted && !declaredHere;
      const compatible = scopedPreference
        ? !variantUnavailableReason(recipe, candidate, prefs.hardware, prefProfile)
        : isPrecisionCompatible(prefProfile, v) && isHardwareSupported(recipe, prefs.hardware) && isVariantHardwareSupported(v, prefs.hardware, prefProfile);
      if (prefProfile?.brand === "NVIDIA" && !restrictedElsewhere && compatible) {
        setHwId(prefs.hardware);
        setParam("hardware", prefs.hardware);
        restoredFitsHw = prefProfile;
        if (candidate !== variant) {
          restoredVariant = candidate;
          setVariant(candidate);
          if (!searchParams.has("features")) setFeatures(defaultFeaturesFor(prefs.hardware, candidate));
          if (!searchParams.has("fmode")) setFeatureModes(variantDefaultModes(candidate, prefs.hardware));
        }
      }
    }
    // The hardware this mount settles on (URL > restored pref > default).
    const resolvedHwId = restoredFitsHw ? prefs.hardware : hwId;

    const rs = loadRecipeState(recipe.hf_id);
    // Saved as `frontend_choice`: a `frontend` saved before Auto existed meant
    // "no variable" for Python, which the Python pill no longer renders.
    if (!searchParams.get("frontend") && rs.frontend_choice && taxonomy.frontends?.[rs.frontend_choice]) {
      const f = resolveFrontend(recipe, rs.frontend_choice, taxonomy, recipe.meta?.supported_variants?.[resolvedHwId] ? recipe.variants[restoredVariant] : undefined);
      setFrontend(f);
      // Always, like the pill: the default a link without it opens on depends on
      // the variant (`supported_frontends`), which can still change below.
      setParam("frontend", f);
    }
    if (!linkedPool && !linkedPreset?.strategy && !searchParams.get("strategy") && rs.strategy &&
        effectiveCompatibleStrategies(recipe).includes(rs.strategy) &&
        strategies[rs.strategy]?.deploy_type !== "kv_store_lb") {
      setStrategyOverride(rs.strategy);
      setParam("strategy", rs.strategy);
    }
    if (!searchParams.has("features") && Array.isArray(rs.features)) {
      const recipeFeatures = Object.keys(recipe.features || {});
      const restored = rs.features.filter((f) => recipeFeatures.includes(f));
      setFeatures(restored);
      // Empty when they match this hardware's defaults, like the pills write it.
      setParam("features", featuresToUrl(restored, resolvedHwId, restoredVariant));
    }
    // The non-scalable fixups below see the hardware this mount settles on.
    const resolvedHw = taxonomy.hardware_profiles?.[resolvedHwId];
    const resolvedScalable = isHardwareScalable(resolvedHw);
    // KV offload restores separately from the serving strategy: "simple" is
    // always valid; a Mooncake pick must also be usable on the hardware this
    // mount settles on (scalable + not opted out) — restoring it onto a
    // non-scalable profile would only trip the downgrade effect and hide the
    // pick until the user returns to supported hardware.
    let restoredPool = linkedPool;
    if (!linkedPool && !searchParams.has("kv_offload") && rs.kvOffload &&
        (taxonomy.kv_offload?.[rs.kvOffload] ||
          (strategies[rs.kvOffload]?.deploy_type === "kv_store_lb" &&
            resolvedScalable && isKvStoreBrandSupported(resolvedHw) && isKvStoreSupported(rs.kvOffload, resolvedHwId)))) {
      const savedPool = restorePoolPreference(recipe, resolvedHwId, restoredVariant, searchParams, rs);
      const pool = recipe.presets?.[savedPool];
      const nodesAllowPool = !pool?.single_engine_pool || !searchParams.has("nodes") || nodeCount === 1;
      if ((pool && nodesAllowPool) || !isAscendPoolOption(rs.kvOffload)) {
        setKvOffload(rs.kvOffload);
        setParam("kv_offload", rs.kvOffload);
        if (pool) {
          restoredPool = savedPool;
          // The same scope reset handles a restored pick and a click in the Preset row.
          if (resolvedHwId !== hwId || pool.strategy !== activeStrategy) pendingPreset.current = savedPool;
          setPresetPick(savedPool);
          setStrategyOverride(pool.strategy);
          setParam("strategy", pool.strategy);
          setParam("preset", savedPool);
        }
      }
    }
    if (!searchParams.get("kv_instances")) {
      const savedInstances = parseInt(rs.kvInstances, 10);
      if (Number.isFinite(savedInstances) && savedInstances >= 1 && savedInstances <= 16) {
        setKvInstances(savedInstances);
        // Only a Mooncake topology reads the count; its default stays out.
        const topo = sp.get("kv_offload");
        if (strategies[topo]?.deploy_type === "kv_store_lb") {
          setParam("kv_instances", savedInstances === (strategies[topo].default_instances || 2) ? "" : String(savedInstances));
        }
      }
    }
    // Non-scalable hardware can't shard an oversized variant. If we land on one
    // (e.g. ?hardware=dgx_station_gb300, or a restored DGX preference) with a
    // variant that doesn't fit, fall to the largest variant that does. URL
    // ?variant= still wins.
    if (!searchParams.get("variant") && resolvedHw && !resolvedScalable) {
      const v = recipe.variants?.[restoredVariant] || recipe.variants?.default || {};
      if (!fitsSingleNode(resolvedHw, v, resolvedHwId)) {
        const fitting = pickFittingVariant(recipe, resolvedHw, resolvedHwId);
        if (fitting && fitting !== restoredVariant) setVariant(fitting);
      }
    }
    // Nodes: prefer the saved value; otherwise auto-bump if the resolved
    // hardware can't fit single-node (mirrors `setHw`'s bump). Non-scalable
    // hardware never bumps — it's locked to one node.
    if (!searchParams.has("nodes") && recipe.presets?.[restoredPool]?.single_engine_pool) {
      setNodeCount(1);
    } else if (!searchParams.get("nodes") && initial.nodes == null && supportsMultiNode && resolvedScalable) {
      const saved = parseInt(rs.nodes, 10);
      const v = recipe.variants?.[restoredVariant] || recipe.variants?.default || {};
      const multi = resolvedHw && needsMultiNode(recipe, strategies, resolvedHw, v, resolvedHwId);
      // Never restore below the strategy_min_gpus floor of the strategy this
      // mount settles on (K3 on H100, K3.1 on TPU): a saved or generic 2-node
      // pick is not a valid config there, but is for a strategy with a lower bar.
      const floor = multi && resolvedHw
        ? multiNodeFloor(recipe, strategies, resolvedHw, resolvedHwId, searchParams.get("strategy") || rs.strategy)
        : 1;
      const atFloor = (base) => Math.min(MAX_NODES, Math.max(base, floor));
      if ([1, 2].includes(saved)) {
        // A saved single-node pick can't stand where no single-node strategy is offered.
        const single = resolvedHw && multiNodeUnavailable(recipe, strategies, resolvedHw, v, resolvedHwId);
        const n = atFloor(saved === 1 && multi ? 2 : saved > 1 && single ? 1 : saved);
        setNodeCount(n);
        setParam("nodes", n === 1 ? "" : String(n));
      } else if (restoredFitsHw && multi) {
        setNodeCount(atFloor(2));
      }
    }
    const qs = sp.toString();
    if (qs !== searchParams.toString()) restoredQs.current = qs;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Recipes without a multi_node_* / pd_cluster strategy can't scale beyond
  // one node — force nodeCount to 1 in that case, even if the URL says
  // otherwise. (Nodes means nodes PER INSTANCE under Mooncake too; the
  // instance count is a separate axis and doesn't need multi-node support.)
  const supportsMultiNode = effectiveCompatibleStrategies(recipe).some(
    (s) => s.startsWith("multi_node_") || s === "pd_cluster"
  );
  const [nodeCount, setNodeCount] = useState(() => {
    if (!supportsMultiNode) return 1;
    if (!searchParams.has("nodes") && recipe.presets?.[linkedPool]?.single_engine_pool) return 1;
    const initialHwId = recipe.meta?.supported_variants ? initial.hwId : (requestedHwId || initial.hwId);
    const initialHw = taxonomy.hardware_profiles?.[initialHwId];
    // Non-scalable hardware (single-GPU workstation) is single-node by
    // definition — ignore any ?nodes= pin.
    if (initialHw && !isHardwareScalable(initialHw)) return 1;
    // Start on multi-node when the initial hardware can't run single-node
    // (doesn't fit, or no single-node strategy offered). Same check the
    // hardware-change handler runs; it also overrides a ?nodes=1 pin, whose
    // pill is disabled there.
    const v = recipe.variants?.[variant] || recipe.variants?.default || {};
    const multi = initialHw && needsMultiNode(recipe, strategies, initialHw, v, initialHwId);
    const urlN = searchParams.get("nodes") || initial.nodes;
    if (urlN) {
      const n = parseInt(urlN, 10);
      if (n === 1 && multi) return 2;
      if (n > 1 && initialHw && multiNodeUnavailable(recipe, strategies, initialHw, v, initialHwId)) return 1;
      // Any count up to MAX_NODES: a preset can select one beyond 2 (a lane at
      // four trays), and the reconcile effect below snaps a count that isn't
      // among this hardware's options back.
      return Number.isInteger(n) && n >= 1 && n <= MAX_NODES ? n : 1;
    }
    if (multi) {
      // Start at the linked (else recommended) strategy's strategy_min_gpus
      // floor on this hardware, not the generic 2: a floor above 2 (K3 on H100,
      // K3.1 on TPU) otherwise SSRs a below-floor config until the reconcile
      // effect snaps it up after hydration. resolveSelection lands on the same
      // count, so a shared link and its .md twin agree.
      return multiNodeFloor(recipe, strategies, initialHw, initialHwId, searchParams.get("strategy"));
    }
    return 1;
  });
  // PD-specific per-role node counts. Only surfaced when the active strategy
  // is `pd_cluster`; ignored otherwise. Defaults come from the recipe's
  // strategy_overrides block, else 1 for each role. `?prefill_nodes=1&decode_nodes=4`
  // persists in the URL so shares round-trip.
  //
  // `nodes` accepts two shapes: a bare integer (same default for every hw)
  // or a hardware-keyed map `{ default, <hwId>… }` for per-hw defaults (e.g.
  // GB200 = 2, GB300 = 1). Unmatched hw falls through to the VRAM fit.
  // Tuned-preset pick (recipe-presets.js): null follows the recipe default
  // for this hardware + strategy, "baseline" opts out, a key selects it.
  const [presetPick, setPresetPick] = useState(() => {
    const pick = searchParams.get("preset");
    return linkedPool || (isAscendPoolOption(recipe.presets?.[pick]?.select?.kv_offload) ? "baseline" : pick) || null;
  });
  const [siteBindings, setSiteBindings] = useState({});
  const [poolMode, setPoolMode] = useState(() => linkedPool && searchParams.get("pool_mode") === "new" ? "new" : "existing");
  useEffect(() => {
    const restoreMode = () => {
      const query = new URLSearchParams(window.location.search);
      const selected = requestedPoolPreset(recipe, hwId, variant, query.get("kv_offload"), query.get("preset"), query.get("strategy"));
      setPoolMode(selected && selected === presetPick && query.get("pool_mode") === "new" ? "new" : "existing");
    };
    window.addEventListener("popstate", restoreMode);
    return () => window.removeEventListener("popstate", restoreMode);
  }, [recipe, hwId, variant, presetPick]);
  const poolInputs = useMemo(() => ({ ...siteBindings[presetPick], pool_mode: poolMode }), [siteBindings, presetPick, poolMode]);
  // Point pick within the active preset (`?point=`); null follows its default point.
  const [pointPick, setPointPick] = useState(() => searchParams.get("point") || null);
  // PD pool defaults read the recipe with the pd_cluster preset in effect
  // mounted, since a preset may own the pools' nodes and parallelism.
  const pdPresetKey = resolvePresetKey(recipe, hwId, "pd_cluster", presetPick, variant);
  const rawPdPreset = recipe.presets?.[pdPresetKey];
  const pdPreset = useMemo(
    () => effectivePdPreset(rawPdPreset, pointPick, recipe, strategies.pd_cluster, taxonomy.hardware_profiles?.[hwId], hwId),
    [rawPdPreset, pointPick, recipe, strategies.pd_cluster, taxonomy, hwId],
  );
  const pdRecipe = useMemo(
    () => withPreset(recipe, pdPresetKey, hwId, "pd_cluster", { variantKey: variant, effectivePreset: pdPreset }),
    [recipe, pdPresetKey, hwId, variant, pdPreset],
  );
  const [pdInstancePicks, setPdInstancePicks] = useState(() => ({
    prefill: searchParams.get("prefill_instance"), decode: searchParams.get("decode_instance"),
  }));
  const pdPrefillInstance = pdInstanceIndex(pdInstancePicks.prefill, pdPreset?.roles?.prefill?.instances?.length);
  const pdDecodeInstance = pdInstanceIndex(pdInstancePicks.decode, pdPreset?.roles?.decode?.instances?.length);
  const pdDefaults = useMemo(() => {
    const v = recipe.variants?.[variant] || recipe.variants?.default || {};
    const hw = taxonomy.hardware_profiles?.[hwId];
    const pickNodes = (role) => pdPoolDefaultNodes(pdRecipe, role, hw, hwId, v, pdPreset?.roles?.[role]?.devices);
    return { prefill: pickNodes("prefill"), decode: pickNodes("decode") };
  }, [recipe, pdRecipe, pdPreset, taxonomy, hwId, variant]);
  const [pdPrefillNodes, setPdPrefillNodes] = useState(() => {
    const n = parseInt(searchParams.get("prefill_nodes") || "", 10);
    return Number.isFinite(n) && n > 0 ? Math.min(MAX_NODES, n) : pdDefaults.prefill;
  });
  const [pdDecodeNodes, setPdDecodeNodes] = useState(() => {
    const n = parseInt(searchParams.get("decode_nodes") || "", 10);
    return Number.isFinite(n) && n > 0 ? Math.min(MAX_NODES, n) : pdDefaults.decode;
  });
  // Re-sync per-role node state with hw-specific defaults when hw changes,
  // unless the URL pins a value (shareable links must survive hw switches).
  useEffect(() => {
    if (!searchParams.get("prefill_nodes")) setPdPrefillNodes(pdDefaults.prefill);
    if (!searchParams.get("decode_nodes")) setPdDecodeNodes(pdDefaults.decode);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pdDefaults]);
  // PD-pool parallelism modes offered for this recipe, derived from
  // compatible_strategies (TP / TEP / DEP). A single-mode list (e.g. dense
  // models with only TP) hides the per-pool pills entirely.
  const pdModes = useMemo(() => pdPoolModes(recipe), [recipe]);
  // Default per-role parallelism: recipe strategy_overrides (a mode or a
  // per-hw map, like `nodes`) → strategy YAML → "tp", clamped to an offered mode.
  const pdDefaultPar = useMemo(() => {
    const hw = taxonomy.hardware_profiles?.[hwId];
    const pick = (role) => {
      const d = pdRoleParallelism(pdRecipe, strategies?.pd_cluster, role, hw, hwId);
      return pdModes.includes(d) ? d : pdModes[0];
    };
    return { prefill: pick("prefill"), decode: pick("decode") };
  }, [pdRecipe, strategies, taxonomy, pdModes, hwId]);
  const [pdPrefillPar, setPdPrefillPar] = useState(() => {
    const p = searchParams.get("prefill_mode");
    return p && pdModes.includes(p) ? p : pdDefaultPar.prefill;
  });
  const [pdDecodePar, setPdDecodePar] = useState(() => {
    const p = searchParams.get("decode_mode");
    return p && pdModes.includes(p) ? p : pdDefaultPar.decode;
  });
  // Re-sync per-role parallelism with hw-specific defaults when hw changes,
  // unless the URL pins a mode (same rule as the node counts above).
  useEffect(() => {
    if (!searchParams.get("prefill_mode")) setPdPrefillPar(pdDefaultPar.prefill);
    if (!searchParams.get("decode_mode")) setPdDecodePar(pdDefaultPar.decode);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pdDefaultPar]);
  // Which DP rank's command to render for each DEP pool. User can bump this
  // to see e.g. rank 7's command — illustrates that each rank differs only in
  // --data-parallel-rank, CUDA_VISIBLE_DEVICES, and the per-host ports.
  const [pdPrefillRank, setPdPrefillRank] = useState(() => {
    const n = parseInt(searchParams.get("prefill_rank") || "0", 10);
    return Number.isFinite(n) && n >= 0 ? n : 0;
  });
  const [pdDecodeRank, setPdDecodeRank] = useState(() => {
    const n = parseInt(searchParams.get("decode_rank") || "0", 10);
    return Number.isFinite(n) && n >= 0 ? n : 0;
  });
  // PD router selection is only used under pd_cluster.
  const [pdRouter, setPdRouter] = useState(() =>
    ["dynamo", "smg", "ascend"].includes(searchParams.get("pd_router")) ? searchParams.get("pd_router") : "vllm"
  );
  // PD KV transfer connector (pd_cluster.yaml `connectors`); null = the default.
  const [pdConnector, setPdConnector] = useState(() => {
    const v = searchParams.get("pd_connector");
    return v && strategies.pd_cluster?.connectors?.[v] ? v : null;
  });
  const [pdTransport, setPdTransport] = useState(() =>
    recipe.model?.smg_grpc && searchParams.get("pd_transport") === "grpc" ? "grpc" : "http"
  );
  const [strategyOverride, setStrategyOverride] = useState(() => {
    // A kv_store id in ?strategy= must never become the serving strategy —
    // Mooncake selection travels in ?kv_offload= instead.
    const preset = recipe.presets?.[presetPick];
    const s = searchParams.get("strategy") || (scopedVariants || isAscendPoolOption(preset?.select?.kv_offload) ? preset?.strategy || "" : "");
    return strategies[s]?.deploy_type === "kv_store_lb" ? "" : s;
  });
  // KV offload: "" = off, a taxonomy option key ("simple"/"lmcache") whose
  // connector args append to the current serving strategy, or a kv_store_lb
  // strategy id (Mooncake) that COMPOSES with it — each instance runs the
  // selected strategy's command wrapped in the router/master deployment shell.
  const [kvOffload, setKvOffload] = useState(searchParams.get("kv_offload") || "");
  // Mooncake instance count — independent vLLM engines sharing the KV pool.
  // Orthogonal to nodeCount (which stays "nodes per instance"). null = follow
  // the active topology's default_instances (distributed: 1, centralized: 2);
  // only read when a Mooncake mode is active.
  const [kvInstances, setKvInstances] = useState(() => {
    const n = parseInt(searchParams.get("kv_instances") || "", 10);
    return Number.isFinite(n) && n >= 1 && n <= 16 ? n : null;
  });
  // Which instance's command the vLLM tab renders (0-based, URL 0 omitted) —
  // same pattern as PD's per-pool node selector. Only the multi-node
  // --master-addr naming differs between instances.
  const [kvInstanceIdx, setKvInstanceIdx] = useState(() => {
    const n = parseInt(searchParams.get("kv_instance") || "0", 10);
    return Number.isFinite(n) && n >= 0 ? n : 0;
  });
  // Decode Context Parallelism pick: null follows the recipe default, 1 = Off,
  // N = that DCP size. Only read when the recipe declares decode_context_parallel.
  const [dcpSize, setDcpSize] = useState(() => {
    const n = parseInt(searchParams.get("dcp") || "", 10);
    return Number.isFinite(n) && n >= 1 ? n : null;
  });
  // Default-on features = (all features) − (recipe.opt_in_features) − (recipe.hardware_opt_in_features[hwId]).
  // The per-hw override lets a recipe suppress a feature's default on specific
  // hardware (e.g. GB200's 4-GPU trays make --mm-encoder-tp-mode data unnecessary).
  const defaultFeaturesFor = useCallback(
    (hw, variantKey) => {
      const optIn = new Set(recipe.opt_in_features || []);
      for (const f of recipe.hardware_opt_in_features?.[hw] || []) optIn.add(f);
      // A variant that declares a preferred mode for a feature (`default_modes`)
      // wants that feature on — un-opt-in it for this variant. E.g. selecting
      // the fused DSpark checkpoint auto-enables spec_decoding (default: dspark).
      const v = recipe.variants?.[variantKey] || {};
      const forced = new Set(Object.keys(v.default_modes || {}));
      return Object.keys(recipe.features || {}).filter((f) =>
        isFeatureAllowedForVariant(v, f) && (forced.has(f) || !optIn.has(f)));
    },
    [recipe]
  );

  // Omit features from the URL when they match the defaults for this
  // hardware, variant and (when supplied) preset.
  const featuresToUrl = useCallback(
    (arr, hw, variantKey, presetFeatures = {}) => {
      const want = new Set(defaultFeaturesFor(hw, variantKey));
      for (const [f, value] of Object.entries(presetFeatures)) {
        if (value === false) want.delete(f);
        else if (recipe.features?.[f] && isFeatureAllowedForVariant(recipe.variants?.[variantKey], f)) want.add(f);
      }
      const selected = arr.filter((f) => recipe.features?.[f] && isFeatureAllowedForVariant(recipe.variants?.[variantKey], f));
      const got = new Set(selected);
      const same = want.size === got.size && [...want].every((f) => got.has(f));
      return same ? "" : selected.join(",") || "none";
    },
    [recipe, defaultFeaturesFor]
  );

  const [features, setFeatures] = useState(() => {
    const fp = searchParams.get("features");
    if (fp !== null) return fp.split(",").filter((f) => recipe.features?.[f]);
    return defaultFeaturesFor(hwId, variant);
  });

  // Features that are single-select ("pick one of N") rather than boolean —
  // they declare a `modes` map (e.g. spec_decoding → MTP / DFlash / DSpark).
  const featuredModeKeys = useMemo(
    () => Object.keys(recipe.features || {}).filter((k) => recipe.features[k]?.modes),
    [recipe]
  );
  // Default sub-mode per modes-feature for a given variant: a variant can steer
  // it via `default_modes: { <feature>: <mode> }` (e.g. the DSpark checkpoint
  // variant defaults spec_decoding to the dspark method); otherwise it falls
  // back to the feature's own `default_mode`. This keeps the two axes clean —
  // the variant owns model_id (the served checkpoint), the mode owns args (the
  // --speculative-config) — while letting a checkpoint pick its natural method.
  const variantDefaultModes = useCallback(
    (variantKey, hardware = hwId) => {
      const v = recipe.variants?.[variantKey] || recipe.variants?.default || {};
      const hp = taxonomy.hardware_profiles?.[hardware];
      const out = {};
      for (const k of featuredModeKeys) {
        out[k] = resolveModeKey(recipe.features[k], k, v, variantKey, hp, hardware, undefined);
      }
      return out;
    },
    [recipe, featuredModeKeys, taxonomy, hwId]
  );
  const defaultModes = useMemo(() => variantDefaultModes(variant), [variantDefaultModes, variant]);

  // Selected sub-mode per modes-feature. URL param `fmode` is a comma list of
  // `key:mode` pairs; defaults (for the active variant) are omitted so links stay clean.
  const parseFmode = useCallback((raw) => {
    const out = {};
    if (!raw) return out;
    for (const pair of raw.split(",")) {
      const [k, m] = pair.split(":");
      if (k && m && recipe.features?.[k]?.modes?.[m]) out[k] = m;
    }
    return out;
  }, [recipe]);
  const [featureModes, setFeatureModes] = useState(() => ({
    ...variantDefaultModes(variant),
    ...parseFmode(searchParams.get("fmode")),
  }));
  const featureModesToUrl = useCallback(
    (modes, variantKey) => {
      const defs = variantDefaultModes(variantKey);
      const parts = [];
      for (const k of featuredModeKeys) {
        if (modes[k] && modes[k] !== defs[k]) parts.push(`${k}:${modes[k]}`);
      }
      return parts.join(",");
    },
    [featuredModeKeys, variantDefaultModes]
  );

  // Restore saved sub-mode picks (URL wins). Separate from the main mount
  // effect so it runs after featureModes is declared.
  useEffect(() => {
    if (searchParams.get("fmode") || featuredModeKeys.length === 0) return;
    const rs = loadRecipeState(recipe.hf_id);
    if (rs.featureModes && typeof rs.featureModes === "object") {
      const restored = {};
      for (const k of featuredModeKeys) {
        const m = rs.featureModes[k];
        if (m && recipe.features[k]?.modes?.[m]) restored[k] = m;
      }
      if (Object.keys(restored).length) setFeatureModes((prev) => ({ ...prev, ...restored }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Advanced tuning flags (defaults off) — toggled independently from features
  const [advanced, setAdvanced] = useState(() => {
    const ap = searchParams.get("advanced");
    return ap ? ap.split(",").filter(Boolean) : [];
  });

  // Cluster endpoints — substitution map for $VAR / NODE_N placeholders that
  // appear in rendered commands. Mirrors localStorage so a user fills once
  // per cluster and every recipe page reuses it. Empty values leave the
  // placeholder as-is.
  const [endpoints, setEndpoints] = useState({});
  useEffect(() => {
    setEndpoints(loadEndpoints());
  }, []);
  const updateEndpoint = useCallback((name, value) => {
    setEndpoints((prev) => {
      const next = { ...prev };
      if (value === undefined || value === null || value === "") delete next[name];
      else next[name] = value;
      return next;
    });
    saveEndpoint(name, value);
  }, []);
  const resetEndpoints = useCallback(() => {
    setEndpoints({});
    clearEndpoints();
  }, []);

  // Per-recipe advanced options declared under top-level `advanced_options:` in
  // the YAML are merged with the global presets so a recipe can surface its
  // own toggles (e.g. model-specific kernel backends) without code changes.
  const advancedOptions = useMemo(
    () => [...ADVANCED_OPTIONS, ...(recipe.advanced_options || [])],
    [recipe]
  );
  const advancedById = useMemo(
    () => Object.fromEntries(advancedOptions.map((o) => [o.id, o])),
    [advancedOptions]
  );

  // Install mode (pip | docker). Drives both the Install block's active tab
  // and the command rendering below: pip mode shows `vllm serve ...`, docker
  // mode wraps the same command in `docker run ...`. Default follows the
  // recipe's `model.install` key order — if `docker` is declared first, it
  // wins; otherwise pip is the default.
  const initialInstallMode = useMemo(() => {
    const install = recipe.model?.install || {};
    if (install.docker === false) return "pip";
    if (install.pip === false) return "docker";
    const keys = Object.keys(install).filter((k) => k === "pip" || k === "docker");
    return keys[0] === "docker" ? "docker" : "pip";
  }, [recipe]);
  const [installMode, setInstallMode] = useState(initialInstallMode);

  // CUDA variant selector for the NVIDIA docker image tag. State holds the
  // raw suffix (`"cu129"` | `"cu130"`) or `"default"` for the upstream base
  // tag (currently CUDA 13). Only surfaced for NVIDIA — AMD / TPU don't ship
  // paired CUDA variants.
  const [dockerCudaVariant, setDockerCudaVariant] = useState("default");

  // ── Derived ──
  const currentVariant = recipe.variants?.[variant] || recipe.variants?.default || {};
  const effectiveFeatures = useMemo(
    () => features.filter((f) => recipe.features?.[f] && isFeatureAllowedForVariant(currentVariant, f)),
    [recipe, currentVariant, features]
  );
  const availableFeatures = Object.entries(recipe.features || {}).filter(([key]) =>
    isFeatureAllowedForVariant(currentVariant, key)
  );
  // A feature that adds a KV connector (HiSparse) sits with the KV Offload row
  // as its own toggle: it composes with every offload option rather than
  // replacing one, so it can't be a pill on that single-select row.
  const kvConnectorFeatures = availableFeatures.filter(([, f]) => f?.kv_connector);
  const generalFeatures = availableFeatures.filter(([, f]) => !f?.kv_connector);

  const hub = taxonomy.model_hubs?.[currentVariant.hub];
  const variantLink = checkpointLink(recipe, currentVariant, taxonomy);
  const coverage = useMemo(() => recipeCoverage(recipe, taxonomy), [recipe, taxonomy]);

  // All hardware profiles grouped by brand, sorted by architectural generation
  // within brand (oldest → newest; matches the semianalysis GPU timeline).
  const hwByBrand = useMemo(() => {
    const NVIDIA_ORDER = ["h100", "h200", "b200", "gb200", "b300", "gb300", "vr200", "rtx_pro_5000", "rtx_pro_6000", "dgx_spark_gb10", "rtx_4090_2x", "rtx_5090_2x", "dgx_station_gb300"];
    const AMD_ORDER = ["mi300x", "mi325x", "mi355x"];
    const PPU_ORDER = ["810e", "m890"];
    const rankIn = (list, id) => {
      const i = list.indexOf(id);
      return i === -1 ? 9999 : i;
    };
    // `restricted` profiles (e.g. TPU) only appear when the recipe explicitly
    // lists them in `meta.hardware` — keeps specialty hardware out of the
    // picker for recipes that haven't been validated on it.
    const declared = recipe.meta?.hardware || {};
    const groups = {};
    for (const [id, p] of Object.entries(taxonomy.hardware_profiles || {})) {
      if (p.restricted && !(id in declared)) continue;
      const brand = p.brand || "Other";
      if (!groups[brand]) groups[brand] = [];
      groups[brand].push([id, p]);
    }
    for (const [brand, profiles] of Object.entries(groups)) {
      const list = brand === "NVIDIA" ? NVIDIA_ORDER : brand === "AMD" ? AMD_ORDER : brand === "Zhenwu" ? PPU_ORDER : [];
      profiles.sort((a, b) => {
        const ra = rankIn(list, a[0]);
        const rb = rankIn(list, b[0]);
        if (ra !== rb) return ra - rb;
        return (a[1].vram_gb || 0) - (b[1].vram_gb || 0);
      });
    }
    const brandOrder = ["NVIDIA", "AMD"];
    return Object.entries(groups).sort(
      ([a], [b]) => {
        const ai = brandOrder.indexOf(a);
        const bi = brandOrder.indexOf(b);
        if (ai === -1 && bi === -1) return a.localeCompare(b);
        if (ai === -1) return 1;
        if (bi === -1) return -1;
        return ai - bi;
      }
    );
  }, [taxonomy, recipe.meta?.hardware]);

  const hwProfile = taxonomy.hardware_profiles?.[hwId] || {};
  // A generic variant and its source show as one pill: whichever runs here.
  // A generic variant and its source read the same (variantDisplay).
  const currentVariantDescription = variantDisplay(recipe, variant).description;
  const hiddenVariants = useMemo(
    () => hiddenTwinVariants(recipe, (v) => variantRunsOnHardware(hwProfile, v, hwId)),
    [recipe, hwProfile, hwId],
  );
  // The features the command actually carries: a pick stays in `features` across
  // a hardware switch (its pill is struck through and comes back on return), but
  // notes, the method row and the troubleshooting match must treat it as off.
  const activeFeatures = useMemo(
    () => effectiveFeatures.filter((f) => isFeatureSupportedOnHardware(recipe.features?.[f], hwProfile, hwId)),
    [effectiveFeatures, recipe.features, hwProfile, hwId],
  );
  // Non-scalable hardware (single-GPU workstation, e.g. DGX Station) can't add
  // nodes, so multi-node is off and variants that don't fit are disabled.
  const hwScalable = isHardwareScalable(hwProfile);

  const recommended = useMemo(() => recommendStrategy(recipe, hwProfile, nodeCount), [recipe, hwProfile, nodeCount]);

  const perNode = hwProfile?.gpu_count || 8;
  // Nodes a strategy (or PD pool mode) needs to clear its `strategy_min_gpus`
  // floor on the active hardware — the floor itself can be hardware-conditional
  // (a per-GPU-id block), hence hwId as well as the GPUs per node.
  const nodesNeededFor = useCallback(
    (key, devicesPerNode = perNode) => nodesForStrategy(recipe, key, devicesPerNode, hwId),
    [recipe, perNode, hwId]
  );

  // Node-count pills: 1 / 2, plus whatever count an offered strategy's floor
  // demands (DEP≥16 → 4 on a 4-GPU tray). No floor → exactly [1, 2].
  const nodeOptions = useMemo(() => {
    const needed = Math.max(
      0,
      ...effectiveCompatibleStrategies(recipe).map((s) => nodesForStrategy(recipe, s, perNode, hwId)),
    );
    // Node counts this GPU's presets select (a lane at 4 nodes) are options
    // too, or the reconcile effect below would snap them back.
    const presetNodes = Object.values(recipe.presets || {})
      .filter((p) => p.hardware === hwId)
      .flatMap((p) => [p.select?.nodes, ...presetPoints(p).map((pt) => pt.select?.nodes)])
      .filter((n) => Number.isInteger(n) && n > 2 && n <= MAX_NODES);
    const base = needed > 2 && needed <= MAX_NODES ? [1, 2, needed] : [1, 2];
    return [...new Set([...base, ...presetNodes])].sort((a, b) => a - b);
  }, [recipe, perNode, hwId]);

  const pdPoolChoices = useMemo(() => matchingPoolPresets(recipe, hwId, "pd_cluster", variant), [recipe, hwId, variant]);
  const pdPoolPick = pdPoolChoices.find((p) => p.key === presetPick);
  const pdPoolChoiceId = useId();
  const compatibleStrategies = useMemo(() => {
    return effectiveCompatibleStrategies(recipe).filter((s) => {
      const strat = strategies[s];
      if (!strat) return false;
      // kv_store_lb deployments live on the KV Offload row, not here.
      if (strat.deploy_type === "kv_store_lb") return false;
      if (nodeCount === 1 && strat.deploy_type === "multi_node") return false;
      if (nodeCount > 1 && strat.deploy_type === "single_node") return false;
      // Listed while reachable at SOME node count, not just the current one —
      // picking it grows the count (selectStrategy).
      return (s === "pd_cluster" && pdPoolChoices.length > 0) || isStrategyReachable(recipe, s, strat.deploy_type, perNode, hwId);
    });
  }, [recipe, strategies, nodeCount, perNode, hwId, pdPoolChoices]);

  // Mooncake KV-store deployments (deploy_type: kv_store_lb) — offered on
  // every recipe by default (omni recipes never reach this row), no
  // compatible_strategies opt-in. Display order = the YAML `order` field
  // (distributed leads, matching the first-click default), alphabetical
  // fallback.
  const compatibleKvStoreStrategies = useMemo(
    () => Object.keys(strategies)
      .filter((s) => strategies[s]?.deploy_type === "kv_store_lb")
      .sort((a, b) =>
        ((strategies[a]?.order ?? 99) - (strategies[b]?.order ?? 99))
        || a.localeCompare(b)
      ),
    [strategies]
  );

  // Mooncake modes follow the repo's fail-open hardware convention: absent =
  // assumed to work; a recipe opts OUT per GPU by marking the strategy × GPU
  // pair `unsupported` under `kv_cache_strategy_hardware`.
  const isKvStoreSupported = useCallback(
    (s, hardwareId = hwId) => recipe.kv_cache_strategy_hardware?.[s]?.[hardwareId] !== "unsupported",
    [recipe, hwId]
  );

  // Serving-strategy per-GPU gate for the Strategy row. The default is
  // compatible_strategies membership (listed = supported everywhere, unlisted
  // = nowhere); `strategy_hardware` overrides per hardware in either
  // direction, maps taking the variant-`tp` keyspace (exact GPU id >
  // generation > brand > `default`). An unsupported pill renders disabled
  // with a tooltip and the active/recommended resolution skips it.
  const isStrategySupported = useCallback(
    (s, hardwareId = hwId) => isStrategySupportedOnHardware(
      recipe, s, taxonomy.hardware_profiles?.[hardwareId], hardwareId
    ),
    [recipe, taxonomy, hwId]
  );

  // PD now sizes each pool independently, so the "2× model VRAM on one node"
  // concern that used to invalidate pd_cluster on small GPUs no longer applies.
  const recommendedServingStrategy = (compatibleStrategies.includes(recommended) && isStrategySupported(recommended))
    ? recommended
    : (compatibleStrategies.find((s) => isStrategySupported(s)) || compatibleStrategies[0] || recommended);
  const activeServingStrategy = (compatibleStrategies.includes(strategyOverride) && (isStrategySupported(strategyOverride) || strategyOverride === "pd_cluster" && pdPoolPick))
    ? strategyOverride
    : recommendedServingStrategy;
  // Downgrade an unusable KV-offload pick instead of rendering a broken
  // command: composing options (taxonomy.kv_offload) can't run under
  // pd_cluster (which owns --kv-transfer-config) or outside their own
  // `strategies` allowlist, and must pass the recipe (`kv_offload_support`)
  // and hardware-brand gates; Mooncake needs scalable hardware not opted out
  // by the recipe. Same helpers as synthesis, so a disabled pill and an
  // empty command can't disagree.
  // Resolved for the selected hardware (`hardware_overrides`), so the install
  // block, description and header all describe this platform's variant.
  const poolChoices = useMemo(() => matchingPoolPresets(recipe, hwId, activeServingStrategy, variant), [recipe, hwId, activeServingStrategy, variant]);
  const kvOffloadOptions = useMemo(() => {
    const profile = taxonomy.hardware_profiles?.[hwId] || {};
    return Object.fromEntries(
      Object.entries(taxonomy.kv_offload || {})
        .filter(([key]) => !isAscendPoolOption(key) || poolChoices.some((p) => p.select.kv_offload === key))
        .map(([k, o]) => [k, resolveKvOffloadOption(o, profile, hwId)])
    );
  }, [taxonomy.kv_offload, taxonomy.hardware_profiles, hwId, poolChoices]);
  const servingPresetKey = resolvePresetKey(recipe, hwId, activeServingStrategy, presetPick, variant);
  const rawPreset = recipe.presets?.[servingPresetKey];
  const servingPreset = useMemo(() => activeServingStrategy === "pd_cluster" ? pdPreset : effectivePreset(rawPreset, pointPick),
    [activeServingStrategy, pdPreset, rawPreset, pointPick]);
  const pdSelect = servingPreset?.select;
  const sharedNode = activeServingStrategy === "pd_cluster" && servingPreset?.shared_node === true;
  const activePoolPreset = poolChoices.find((p) => p.key === presetPick);
  const pcpDeployment = activeServingStrategy === "pd_cluster" && !activePoolPreset ? pdPcpDeployment(pdRecipe, hwProfile, hwId, pdSelect) : null;
  const instanceTransfer = useMemo(() => activeServingStrategy === "pd_cluster" && !activePoolPreset ? pdInstanceTransfer(pdPreset?.roles) : null,
    [activeServingStrategy, activePoolPreset, pdPreset]);
  const requiredTransfer = activePoolPreset?.pd_launch
    ? { router: activePoolPreset.select.pd_router, connector: activePoolPreset.select.pd_connector }
    : pcpDeployment ?? instanceTransfer;
  const layoutRouters = activeServingStrategy === "pd_cluster" ? pdLayoutRouters(pdRecipe, hwProfile, hwId, pdSelect, requiredTransfer) : null;
  const workerRouter = layoutRouters && !layoutRouters.includes(pdRouter) ? layoutRouters[0] : pdRouter;
  const workerConnector = requiredTransfer?.connector ?? pdConnector;
  const kvOffloadAllowedByStrategy = !pcpDeployment && strategyAllowsKvOffload(strategies[activeServingStrategy]);
  // Intel XPU: no KV-offload layer is validated on this backend, so gate every
  // option off (and force the effective selection to Off further down).
  const kvOffloadDisabledByHw = hwProfile?.generation === "xpu";
  const kvOptAllowed = (key) =>
    (!pcpDeployment || isAscendPoolOption(key)) && !kvOffloadDisabledByHw
    && (!isAscendPoolOption(key) || !!poolPresetForSelection(recipe, hwId, activeServingStrategy, variant, key, presetPick))
    && isKvOffloadAllowedForStrategy(kvOffloadOptions[key], activeServingStrategy, strategies[activeServingStrategy])
    && isKvOffloadSupportedForRecipe(kvOffloadOptions[key], key, recipe)
    && isKvOffloadBrandSupported(kvOffloadOptions[key], hwProfile, hwId)
    && isKvOffloadInstallable(kvOffloadOptions[key], recipe, currentVariant, hwProfile, hwId);
  // Disabled reason, most-fixed-first (hardware, recipe, hardware-brand,
  // install path, strategy). Shared by the row pills and the group sub-row.
  const kvDisabledReason = (key) => {
    if (pcpDeployment && !isAscendPoolOption(key)) return pcpDeployment.offloadReason;
    const opt = kvOffloadOptions[key];
    const name = opt?.display_name || key;
    if (isAscendPoolOption(key)) return "Select a matching pool preset for this strategy, hardware and variant.";
    if (kvOffloadDisabledByHw) {
      return `${name} isn't validated on Intel XPU — serve directly with the Docker image.`;
    }
    if (!isKvOffloadSupportedForRecipe(opt, key, recipe)) {
      return recipe.kv_offload_support?.[key] === "unsupported"
        ? `${name} is marked unsupported for this recipe.`
        : `${name} is not enabled for this recipe yet. It stays off until the recipe records a verified run under kv_offload_support.`;
    }
    if (!isKvOffloadBrandSupported(opt, hwProfile, hwId)) {
      const hwName = `${hwProfile.brand ? `${hwProfile.brand} ` : ""}${hwProfile.display_name || hwId}`;
      const brands = opt?.brands || [];
      if (brands.length > 0 && !brands.includes(hwProfile?.brand)) {
        return `${name} runs on ${brands.join(" / ")} hardware only — not available on ${hwName}.`;
      }
      return `${name} is not supported on ${hwName}.`;
    }
    if (!isKvOffloadInstallable(opt, recipe, currentVariant, hwProfile, hwId)) {
      return `${name} installs with pip only (no published image includes it), and this recipe offers no pip install on ${hwProfile.display_name || hwId}.`;
    }
    if (!kvOffloadAllowedByStrategy) {
      return `${name} isn't offered under ${strategies[activeServingStrategy]?.display_name || activeServingStrategy}, which manages its own KV layout across the DP ranks.`;
    }
    return activeServingStrategy === "pd_cluster"
      ? `${name} can't compose with Prefill/Decode, which owns --kv-transfer-config. Simple (on prefill) and Mooncake Store compose with its KV transfer connector instead.`
      : `${name} works with: ${(opt?.strategies || []).map((s) => strategies[s]?.display_name || s).join(", ")}.`;
  };
  // Options sharing a `group` collapse into one pill + member sub-row.
  const kvOffloadGroups = taxonomy.kv_offload_groups || {};
  const kvGroupMembers = {};
  for (const [key, opt] of Object.entries(kvOffloadOptions)) {
    if (opt.group) (kvGroupMembers[opt.group] = kvGroupMembers[opt.group] || []).push(key);
  }
  for (const keys of Object.values(kvGroupMembers)) {
    keys.sort((a, b) => (kvOffloadOptions[a].order ?? 99) - (kvOffloadOptions[b].order ?? 99));
  }
  // Force the effective selection to Off when the hardware disables KV offload
  // (Intel XPU) regardless of a persisted pick from other hardware — keeps the
  // generated command a plain single-instance serve.
  const activeKvOffload = activePoolPreset?.select.kv_offload || (
    isAscendPoolOption(kvOffload) || kvOffloadDisabledByHw
      ? ""
      : kvOffloadOptions[kvOffload]
      ? (kvOptAllowed(kvOffload) ? kvOffload : "")
      : compatibleKvStoreStrategies.includes(kvOffload) && hwScalable
          && kvOffloadAllowedByStrategy
          && isKvStoreBrandSupported(hwProfile) && isKvStoreSupported(kvOffload)
        ? kvOffload
        : "");
  const activeKvGroup = kvOffloadOptions[activeKvOffload]?.group || null;
  const isKvStoreActive = compatibleKvStoreStrategies.includes(activeKvOffload);
  // Mooncake COMPOSES with the serving strategy — parallelism (TP/TEP/DEP,
  // single/multi-node) is orthogonal to the KV layer. Each instance runs the
  // selected strategy's command with the MooncakeStoreConnector appended;
  // synthesis wraps the result in the router/master/(store) deployment shell.
  // Under pd_cluster the per-role MultiConnector path composes instead. The
  // Strategy row therefore stays fully in effect at all times.
  const activeStrategy = activeServingStrategy;
  // Mooncake instance scaling applies (Instances row + per-instance Nodes
  // semantics) on every serving strategy except PD, whose pools size themselves.
  const kvInstancesActive = isKvStoreActive && activeServingStrategy !== "pd_cluster";

  // Keep the Mooncake selection coherent: a pick invalidated by the current
  // hardware (non-scalable or opted out — e.g. a ?hardware= link) is reset in
  // state + URL only. Storage is left alone: deliberate invalidation already
  // cleans it in selectHardware, and wiping it here would destroy a pick
  // saved on supported hardware the moment an unsupported render occurs.
  useEffect(() => {
    if (compatibleKvStoreStrategies.includes(kvOffload) && activeKvOffload !== kvOffload) {
      setKvOffload("");
      syncUrl({ kv_offload: "" });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeKvOffload, kvOffload]);

  // Reconcile the node count with the active strategy's `strategy_min_gpus`
  // bar on THIS hardware, both directions:
  //   grow  — a hardware-conditional floor raises the bar on mount, on a
  //           ?nodes= link and on a hardware switch too, and rendering below
  //           it would emit a command that can't hold the model (K3 on H100:
  //           4 nodes, not the 2-node default);
  //   shrink — the same floor must not LEAK to other hardware: a count grown
  //           for H100's 32-GPU bar sticks at 4 when the user switches to
  //           H200, whose Nodes row only offers 1/2. The pills are the only
  //           way to set a count, so one outside `nodeOptions` can only be a
  //           stale floor from another GPU — snap back to the multi-node
  //           example count (2), still honoring this hardware's own bar.
  // Not under pd_cluster (pools size themselves; the Nodes row isn't shown).
  // Storage is left alone — deliberate picks are saved by the click handlers,
  // and the restore path already clamps to [1, 2].
  useEffect(() => {
    // Workstations can't cluster (count is pinned to 1 elsewhere) and PD
    // pools size themselves — neither wants this row's reconciliation.
    if (!hwScalable || activeStrategy === "pd_cluster") return;
    const needed = nodesNeededFor(activeStrategy);
    let next = nodeCount;
    if (needed > nodeCount && needed <= MAX_NODES) {
      next = needed;
    } else if (nodeCount > 2 && !nodeOptions.includes(nodeCount)) {
      next = Math.min(MAX_NODES, Math.max(2, needed));
    }
    if (next !== nodeCount) {
      setNodeCount(next);
      syncUrl({ nodes: String(next) });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeStrategy, nodeCount, nodesNeededFor, nodeOptions]);

  // Effective TP under single_node_tp, via the shared resolver so the hint
  // is perfectly in sync with the generated command. The resolver accepts a
  // variant TP number/map, a recipe-wide strategy override, or the auto-fit
  // from `variant.vram_minimum_gb` vs per-GPU VRAM.
  const hwGpuCount = typeof hwProfile.gpu_count === "number" ? hwProfile.gpu_count : 1;
  // The preset (at its point) may set the single-node TP size, and pin an image
  // with a frontend the variant's lacks.
  const presetRecipe = useMemo(
    () => withPreset(recipe, resolvePresetKey(recipe, hwId, activeStrategy, presetPick, variant), hwId, activeStrategy, { variantKey: variant, point: pointPick }),
    [recipe, hwId, activeStrategy, presetPick, variant, pointPick]
  );
  const frontendVariant = presetRecipe.variants?.[variant] || currentVariant;
  const effectiveFrontend = resolveFrontend(recipe, frontend, taxonomy, frontendVariant);
  const effectiveTp = resolveSingleNodeTp(
    presetRecipe,
    presetRecipe.variants?.[variant] || currentVariant,
    hwProfile,
    activeStrategy,
    hwId,
  );
  const showTpUsageHint =
    nodeCount === 1
    && activeStrategy === "single_node_tp"
    && (hwProfile?.generation === "cpu" || effectiveTp < hwGpuCount);

  const isSingleNode = nodeCount === 1 && typeof activeStrategy === "string" && activeStrategy.startsWith("single_node_");
  // Intel XPU: the validated deployment is single-node, single-instance vLLM in
  // the official Docker image. KV-offload layers (Simple / LMCache / Mooncake)
  // and multi-node clustering aren't validated on this backend, so gate them off.
  const isXpuHardware = hwProfile?.generation === "xpu";

  // Node-pill viability, mirroring the row's per-pill predicates, so that a
  // hardware with exactly one viable count (a TPU pod's one valid slice size)
  // collapses to just that option instead of showing dead pills. A multi-node
  // count only helps when an enabled multi-node strategy fits within it — a
  // bigger strategy_min_gpus floor just bumps the count up on selection, so
  // such counts are dead weight.
  const shownNodeOptions = useMemo(() => {
    const states = nodeOptions.map((n) => {
      const noMultiNode = n > 1 && (!supportsMultiNode || !hwScalable || isXpuHardware);
      const noMultiNodeStrategy = n > 1 && !noMultiNode &&
        multiNodeUnavailable(recipe, strategies, hwProfile, currentVariant, hwId);
      const singleNodeDoesntFit = n === 1 && !fitsSingleNode(hwProfile, currentVariant, hwId);
      const singleNodeNoStrategy = n === 1 && !singleNodeDoesntFit &&
        needsMultiNode(recipe, strategies, hwProfile, currentVariant, hwId);
      const noStrategyAtThisCount = n > 1 && !noMultiNode && !noMultiNodeStrategy &&
        !effectiveCompatibleStrategies(recipe).some((s) =>
          strategies[s]?.deploy_type === "multi_node" &&
          isStrategySupportedOnHardware(recipe, s, hwProfile, hwId) &&
          nodesNeededFor(s) <= n);
      return { n, disabled: noMultiNode || noMultiNodeStrategy || singleNodeDoesntFit || singleNodeNoStrategy || noStrategyAtThisCount };
    });
    const enabled = states.filter((o) => !o.disabled);
    return enabled.length === 1 ? enabled : states;
  }, [nodeOptions, supportsMultiNode, hwScalable, isXpuHardware, recipe, strategies, hwProfile, currentVariant, hwId, nodesNeededFor]);
  const needGb = variantVramMinimumGb(currentVariant, hwId);
  const availGb = hwProfile.vram_gb;
  const vramShortfall =
    isSingleNode && typeof needGb === "number" && typeof availGb === "number" && availGb > 0 && needGb > availGb
      ? { needGb, availGb, gpuCount: hwGpuCount, hwName: hwProfile.display_name || hwId }
      : null;

  // Dedicated pools can grow to meet a mode's GPU floor. A shared pool has
  // exactly half of one node available.
  const prefillDevices = servingPreset?.roles?.prefill?.devices;
  const decodeDevices = servingPreset?.roles?.decode?.devices;
  const hasDeviceSelection = sharedNode || !!(prefillDevices || decodeDevices);
  const prefillPerNode = sharedNode ? perNode / 2 : prefillDevices?.length ?? perNode;
  const decodePerNode = sharedNode ? perNode / 2 : decodeDevices?.length ?? perNode;
  const fixedPrefillMode = activeServingStrategy === "pd_cluster" && fixedPdRoleMode(pdRecipe, "prefill", hwProfile, hwId);
  const fixedDecodeMode = activeServingStrategy === "pd_cluster" && fixedPdRoleMode(pdRecipe, "decode", hwProfile, hwId);
  const pdAvailableModes = useMemo(() => {
    const supported = (count) => pdModes.filter((m) =>
      isStrategyReachable(recipe, m, sharedNode ? "single_node" : "multi_node", count, hwId));
    return { prefill: fixedPrefillMode ? [fixedPrefillMode] : supported(prefillPerNode),
      decode: fixedDecodeMode ? [fixedDecodeMode] : supported(decodePerNode) };
  }, [pdModes, recipe, prefillPerNode, decodePerNode, hwId, sharedNode, fixedPrefillMode, fixedDecodeMode]);
  const prefillModes = pcpDeployment?.prefillMode ? [pcpDeployment.prefillMode] : pdAvailableModes.prefill;
  const pickPoolMode = (requested, modes, fallback) => modes.includes(requested) ? requested
    : hasDeviceSelection && modes.includes(fallback) ? fallback : (modes[0] || "tp");
  const effPdPrefillPar = pickPoolMode(pdPrefillPar, prefillModes, pdDefaultPar.prefill);
  const requestedDecodeMode = pickPoolMode(pdDecodePar, pdAvailableModes.decode, pdDefaultPar.decode);
  // Floor the sizes too, not just clicks — a pool whose DEFAULT mode carries a
  // floor (K3's decode is dep) would otherwise render below it.
  const requestedPrefillNodes = sharedNode ? 1 : Math.max(pdPrefillNodes, nodesNeededFor(effPdPrefillPar, prefillPerNode));
  const requestedDecodeNodes = sharedNode ? 1 : Math.max(pdDecodeNodes, nodesNeededFor(requestedDecodeMode, decodePerNode));
  const requestedPrefillRank = sharedNode ? 0 : pdPrefillRank;
  const requestedDecodeRank = sharedNode ? 0 : pdDecodeRank;

  const renderPools = useCallback((pools) => {
    const advArgs = advanced.flatMap((id) => advancedById[id]?.args || []);
    return resolveCommand(recipe, variant, activeStrategy, hwId, features, strategies, taxonomy, advArgs,
      nodeCount, pools, featureModes, activeKvOffload || null, { count: kvInstances ?? undefined, current: kvInstanceIdx },
      frontend, workerRouter, pdTransport, activePoolPreset?.pd_launch ? null : dcpSize, presetPick, pointPick, workerConnector, poolInputs);
  }, [recipe, variant, activeStrategy, hwId, features, strategies, taxonomy, advanced, advancedById, nodeCount,
    featureModes, activeKvOffload, kvInstances, kvInstanceIdx, frontend, workerRouter, pdTransport, dcpSize,
    presetPick, pointPick, workerConnector, activePoolPreset, poolInputs]);

  const selection = useMemo(
    () => {
      const pdNodes = activeStrategy === "pd_cluster"
        ? {
          prefill: { nodes: requestedPrefillNodes, rank: requestedPrefillRank, instance: pdPrefillInstance, parallelism: effPdPrefillPar },
          decode: { nodes: requestedDecodeNodes, rank: requestedDecodeRank, instance: pdDecodeInstance, parallelism: requestedDecodeMode },
        }
        : null;
      try {
        const options = pdNodes && pcpDeployment?.router === "ascend" ? {
          modes: pdAvailableModes.decode, defaultMode: pdDefaultPar.decode, listModes: true,
          nodesFor: (mode) => sharedNode ? 1 : Math.max(pdDecodeNodes, nodesNeededFor(mode, decodePerNode)),
        } : null;
        return selectPdDecode(pdNodes, options, renderPools, () => true);
      } catch (error) {
        // A preset can select more nodes than the current row. Keep its
        // selection available so the normal effect can apply that count.
        const failedPreset = servingPreset && {
          selected: servingPresetKey, select: servingPreset.select,
          options: matchingPresets(recipe, hwId, activeStrategy, variant),
          point: servingPreset.point ? { selected: servingPreset.point, options: presetPoints(rawPreset) } : null,
        };
        if (error instanceof RangeError && /^(PCP |Instance topology: |single_engine_pool\b)/.test(error.message)) {
          return { result: { deployType: strategies[activeStrategy]?.deploy_type, nodeCount, deploymentError: error.message, preset: failedPreset } };
        }
        const pdError = error instanceof RangeError && /^(PD |pd_launch\b)/.test(error.message);
        if (!pdError && !(error instanceof AscendMountConflictError)) throw error;
        return { result: { deployType: "pd_cluster", nodeCount, prefill: {}, decode: {}, router: {},
          pdRouter: workerRouter, orchestrator: workerRouter === "ascend" ? "ascend-proxy" : workerRouter,
          deploymentError: error.message,
          preset: failedPreset,
        } };
      }
    },
    [renderPools, recipe, variant, activeStrategy, hwId, strategies, nodeCount, requestedPrefillNodes, requestedDecodeNodes,
      requestedPrefillRank, requestedDecodeRank, pdPrefillInstance, pdDecodeInstance, effPdPrefillPar, requestedDecodeMode, workerRouter, pcpDeployment?.router,
      pdAvailableModes, pdDefaultPar.decode, pdDecodeNodes, nodesNeededFor, decodePerNode, sharedNode,
      servingPresetKey, servingPreset, rawPreset]
  );
  const { result } = selection;
  const poolLayout = result.pdLaunch || result.singleEnginePool;
  const pooledSharedNode = !!result.pdLaunch && result.nodeCount === 1;
  const effPdDecodePar = selection.pools?.decode.parallelism ?? requestedDecodeMode;
  const effPdPrefillNodes = selection.pools?.prefill.nodes ?? requestedPrefillNodes;
  const effPdDecodeNodes = selection.pools?.decode.nodes ?? requestedDecodeNodes;
  const effPdPrefillRank = selection.pools?.prefill.rank ?? requestedPrefillRank;
  const effPdDecodeRank = selection.pools?.decode.rank ?? requestedDecodeRank;
  const pdHasInstances = !!(result.prefill?.instanceCount || result.decode?.instanceCount);
  const prefillTotalNodes = effPdPrefillNodes * (result.prefill?.instanceCount ?? 1);
  const decodeTotalNodes = effPdDecodeNodes * (result.decode?.instanceCount ?? 1);
  const pdTotalNodes = sharedNode ? 1 : prefillTotalNodes + decodeTotalNodes;
  const sharePrefillRank = result.pdLaunch || result.prefill?.instanceCount ? result.prefill.currentNode : effPdPrefillRank;
  const shareDecodeRank = result.pdLaunch || result.decode?.instanceCount ? result.decode.currentNode : effPdDecodeRank;

  // Publish the selection for the sections below the builder (This
  // configuration / Tuned presets / Troubleshooting filter on it).
  const selectedPreset = result?.preset?.selected ?? null;

  // Vercel Analytics: a Pro custom event carries at most two properties, and
  // the page path already names the recipe. `setup` packs the rest into one
  // groupable string: strategy | preset@point (or "baseline" when this
  // hardware has presets and none is in use) | kv:<option>.
  const trackCommandCopy = () => {
    const omni = (recipe.meta?.tasks || []).includes("omni");
    const point = result?.preset?.point?.selected;
    const setup = omni
      ? ["omni", omniTask].filter(Boolean).join(":")
      : [
        activeStrategy,
        result?.preset ? (selectedPreset ? `${selectedPreset}${point ? `@${point}` : ""}` : "baseline") : null,
        activeKvOffload ? `kv:${activeKvOffload}` : null,
      ].filter(Boolean).join("|");
    track("copy_command", { hw: hwId, setup });
  };
  // A preset can run DEP on part of the node (`--data-parallel-size 2`);
  // say so the way the TP hint does.
  const engineArgv = result.singleEnginePool?.serve_argv ?? result.argv;
  const depWidth = isSingleNode && activeStrategy === "single_node_dep" && Array.isArray(engineArgv)
    ? lastIntFlag(engineArgv, "--data-parallel-size", hwGpuCount)
    : hwGpuCount;
  const showDepUsageHint = depWidth < hwGpuCount;
  // The whole selection as an explicit page query, for the `.md` / `.json`
  // forms (Copy page). The address bar reproduces the page too (restored
  // choices are written to it on mount), but syncUrl omits defaults.
  const selectedPoint = result?.preset?.point?.selected ?? null;
  const shareQuery = useMemo(() => {
    const q = new URLSearchParams({ hardware: hwId, variant });
    if ((recipe.meta?.tasks || []).includes("omni")) {
      if (omniTask) q.set("task", omniTask);
      return q.toString();
    }
    q.set("strategy", activeStrategy);
    q.set("features", effectiveFeatures.join(",") || "none");
    const fmode = Object.entries(featureModes).filter(([k, m]) => m && isFeatureAllowedForVariant(currentVariant, k) && recipe.features?.[k]?.modes).map(([k, m]) => `${k}:${m}`);
    if (fmode.length) q.set("fmode", fmode.join(","));
    if (advanced.length) q.set("advanced", advanced.join(","));
    q.set("frontend", result.frontendRequired || effectiveFrontend);
    if (selectedPreset) q.set("preset", selectedPreset);
    if (selectedPoint) q.set("point", selectedPoint);
    if (result.pdLaunch?.pool_mode) q.set("pool_mode", result.pdLaunch.pool_mode);
    if (activeKvOffload) {
      q.set("kv_offload", activeKvOffload);
      if (kvInstances != null) q.set("kv_instances", String(kvInstances));
      if (kvInstanceIdx > 0) q.set("kv_instance", String(kvInstanceIdx));
    }
    if (!result.pdLaunch && dcpSize != null) q.set("dcp", String(dcpSize));
    if (activeStrategy === "pd_cluster") {
      if (!result.pdLaunch) {
        // Larger authored defaults or hardware floors restore from the preset;
        // serializing them as user input would subject them to the URL limit.
        if (effPdPrefillNodes <= MAX_NODES) q.set("prefill_nodes", String(effPdPrefillNodes));
        if (effPdDecodeNodes <= MAX_NODES) q.set("decode_nodes", String(effPdDecodeNodes));
        q.set("prefill_mode", effPdPrefillPar);
        q.set("decode_mode", effPdDecodePar);
        if (pdPrefillInstance > 0) q.set("prefill_instance", String(pdPrefillInstance));
        if (pdDecodeInstance > 0) q.set("decode_instance", String(pdDecodeInstance));
      }
      if (sharePrefillRank > 0) q.set("prefill_rank", String(sharePrefillRank));
      if (shareDecodeRank > 0) q.set("decode_rank", String(shareDecodeRank));
      q.set("pd_router", workerRouter === "ascend" ? result.pdRouter || "vllm" : workerRouter);
      if (workerConnector) {
        const useRenderedConnector = workerConnector === "mooncake_ascend" && !((hasDeviceSelection || instanceTransfer) && result.deploymentError);
        q.set("pd_connector", useRenderedConnector ? result.kvConnector?.selected || "" : workerConnector);
      }
      if (pdTransport !== "http") q.set("pd_transport", pdTransport);
    } else {
      q.set("nodes", String(nodeCount));
    }
    return q.toString();
  }, [recipe, hwId, variant, currentVariant, omniTask, activeStrategy, effectiveFeatures, featureModes, advanced, effectiveFrontend, result.frontendRequired, result.pdRouter, result.pdLaunch, result.kvConnector?.selected, result.deploymentError, hasDeviceSelection, instanceTransfer, selectedPreset, selectedPoint, activeKvOffload, kvInstances, kvInstanceIdx, dcpSize, effPdPrefillNodes, effPdDecodeNodes, effPdPrefillPar, effPdDecodePar, sharePrefillRank, shareDecodeRank, pdPrefillInstance, pdDecodeInstance, workerRouter, workerConnector, pdTransport, nodeCount]);
  useEffect(() => {
    const copyMarkdown = poolLayout ? () => {
      const query = new URLSearchParams(shareQuery);
      const resolved = resolveSelection(recipe, query, strategies, taxonomy, { poolInputs });
      const urls = selectionUrls(window.location.origin, recipe.hf_id, query, hwId);
      return copySelectionMarkdown(recipe, resolved, { strategies, taxonomy, urls });
    } : null;
    publishSelection({ hfId: recipe.hf_id, hwId, strategy: activeStrategy, variant, features: activeFeatures, preset: selectedPreset, query: shareQuery, copyMarkdown });
  }, [recipe, hwId, activeStrategy, variant, activeFeatures, selectedPreset, shareQuery, poolLayout, poolInputs, strategies, taxonomy]);

  // Visual feedback when any rendered command changes. Covers single-node
  // (result.command), multi-node (headCommand), pd_cluster (prefill.command),
  // and omni (resolveCommand's modelId doesn't reflect omni task swaps, so
  // include omniTask explicitly).
  const commandFingerprint = (result.command
    || result.headCommand
    || result.prefill?.command
    || result.vllm?.command
    || "")
    + (omniTask ? `|task:${omniTask}` : "")
    + `|frontend:${frontend}`
    + `|pd_router:${pdRouter}|pd_transport:${pdTransport}|pd_connector:${pdConnector ?? ""}`
    + `|preset:${result.preset?.selected ?? ""}`;
  const [changed, setChanged] = useState(false);
  useEffect(() => {
    setChanged(true);
    const t = setTimeout(() => setChanged(false), 600);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [commandFingerprint]);


  // ── URL sync ──
  // `searchParams` stays stale until the next render, so a click handler and
  // the effects its state change triggers (e.g. the DCP reset on a hardware
  // switch) each call syncUrl in one interaction; building every call on the
  // previous call's pending query keeps them composing instead of the last
  // one reverting the others. replaceQuery writes the address bar without
  // the RSC round trip router.replace makes on every call.
  const pendingQs = useRef(null);
  useEffect(() => { pendingQs.current = null; }, [searchParams]);
  // Write what the mount restored (see restoredQs). Declared after the reset
  // above so it isn't cleared, and through pendingQs so a syncUrl in the same
  // tick (a preset's `select`, a reset effect) builds on it rather than on
  // the stale searchParams.
  useEffect(() => {
    const qs = restoredQs.current;
    if (qs == null) return;
    restoredQs.current = null;
    pendingQs.current = qs;
    replaceQuery(qs);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const selectionRef = useRef(null);
  selectionRef.current = { hardware: hwId, variant, strategy: activeStrategy, kv_offload: activeKvOffload, preset: selectedPreset, point: selectedPoint };
  const syncUrl = useCallback(
    (updates) => {
      const sp = new URLSearchParams(pendingQs.current ?? searchParams.toString());
      if (!Object.hasOwn(updates, "pool_mode") && changesPoolSelection(sp, updates, selectionRef.current)) {
        sp.delete("pool_mode");
        setPoolMode("existing");
      }
      if (applyBuilderQueryUpdates(sp, updates, recommended, selectionRef.current.strategy, !!recipe.meta?.supported_variants)) {
        setPdInstancePicks({});
        setPdPrefillRank(0);
        setPdDecodeRank(0);
      }
      const qs = sp.toString();
      pendingQs.current = qs;
      replaceQuery(qs);
    },
    [searchParams, recommended, recipe]
  );

  // Keep a stale link's explanation visible after its corrected count and
  // rank are written back. Direct .md/.json requests report their own adjustment.
  const [nodeRestore, setNodeRestore] = useState(null);
  useEffect(() => {
    const updates = {};
    const reasons = {};
    const query = new URLSearchParams(pendingQs.current ?? searchParams.toString());
    for (const role of Object.keys(selection.restored ?? {})) {
      const { nodes, rank } = selection.pools[role];
      const prefill = role === "prefill";
      (prefill ? setPdPrefillNodes : setPdDecodeNodes)(nodes);
      (prefill ? setPdPrefillRank : setPdDecodeRank)(rank);
      // A preset switch can also restore the previous pool count. Pin only
      // values the reader actually supplied so future presets keep their defaults.
      for (const [param, value] of [[`${role}_nodes`, nodes], [`${role}_rank`, rank]]) {
        if (query.has(param) && query.get(param) !== String(value)) {
          updates[param] = value ? String(value) : "";
          reasons[role] = selection.restored[role];
        }
      }
    }
    if (Object.keys(updates).length) {
      setNodeRestore({ query: shareQuery, reasons });
      syncUrl(updates);
    } else if (nodeRestore && nodeRestore.query !== shareQuery) {
      setNodeRestore(null);
    }
  }, [selection, searchParams, shareQuery, syncUrl, nodeRestore]);
  const restoreReasons = nodeRestore?.query === shareQuery ? nodeRestore.reasons : selection.restored;

  // ── Handlers ──
  const selectFrontend = (value) => {
    const next = resolveFrontend(recipe, value, taxonomy, frontendVariant);
    setFrontend(next);
    syncUrl({ frontend: next });
    saveRecipeState(recipe.hf_id, { frontend_choice: next, frontend: undefined });
  };

  const selectOmniTask = (key) => {
    setOmniTask(key);
    // Default task key is omitted from the URL so a fresh page-load lands on
    // the recipe author's intended starting task without a noisy `?task=…`.
    const defaultKey = omniTasks[0]?.key;
    syncUrl({ task: key === defaultKey ? "" : key });
  };

  // Preset scope, PD layout and KV changes already have their own handlers.
  // Only drop a frontend when the destination checkpoint excludes it.
  const resetUnsupportedFrontend = (v) => {
    if (!frontend || isFrontendSupported(recipe, frontend, v)) return;
    setFrontend(undefined);
    saveRecipeState(recipe.hf_id, { frontend_choice: undefined });
    return { frontend: "" };
  };

  const selectVariant = (key, presetKey) => {
    if (scopedVariants && variantUnavailableReason(recipe, key, hwId, hwProfile)) return;
    variantChosen.current = !scopedVariants || !presetKey;
    setVariant(key);
    // Swap hardware when precision or an explicit variant allowlist requires
    // it. VRAM alone is not a blocker because scalable profiles can add nodes.
    const v = recipe.variants?.[key] || {};
    const currentProfile = taxonomy.hardware_profiles?.[hwId] || {};
    const updates = { variant: key };
    if (key !== variant && !presetKey && activePoolPreset) {
      setKvOffload("");
      saveRecipeState(recipe.hf_id, kvOffloadPreference(recipe));
      Object.assign(updates, { preset: "", kv_offload: "", point: "" });
    }
    if (!isPrecisionCompatible(currentProfile, v) || !isVariantHardwareSupported(v, hwId, currentProfile)) {
      const next = pickDefaultHardware(taxonomy.hardware_profiles, v, recipe, key);
      setHwId(next);
      updates.hardware = next;
    }
    const nextHwId = updates.hardware || hwId;
    const nextProfile = taxonomy.hardware_profiles?.[nextHwId] || {};
    if (!presetKey) {
      const nextNodes = nodeCountForSelectionChange(
        recipe,
        strategies,
        nextProfile,
        v,
        nextHwId,
        nodeCount,
        { supportsMultiNode, strategyOverride: updates.hardware ? "" : strategyOverride },
      );
      if (updates.hardware) {
        setStrategyOverride("");
        Object.assign(updates, { strategy: "", preset: "", point: "" });
      }
      if (nextNodes !== null || updates.hardware) {
        if (nextNodes !== null) {
          setNodeCount(nextNodes);
          updates.nodes = nextNodes === 1 ? "" : String(nextNodes);
        }
        saveRecipeState(recipe.hf_id, {
          ...(updates.hardware ? { strategy: undefined } : {}),
          ...(nextNodes !== null ? { nodes: nextNodes } : {}),
        });
      }
    }
    if (key !== variant && (scopedVariants || recipe.meta?.supported_variants?.[updates.hardware])) {
      Object.assign(updates, { preset: "", point: "" }, resetUnsupportedFrontend(v));
    }
    // Reset spec-decoding mode(s) to the new variant's preferred default so
    // picking the DSpark checkpoint auto-selects the DSpark method (and picking
    // a plain-precision variant falls back to MTP). A manual mode pick after
    // this still wins until the next variant switch.
    if (featuredModeKeys.length) {
      const nextModes = variantDefaultModes(key);
      setFeatureModes(nextModes);
      updates.fmode = featureModesToUrl(nextModes, key);
      saveRecipeState(recipe.hf_id, { featureModes: nextModes });
    }
    // Enable features the new variant forces on (`default_modes`, e.g. the
    // DSpark checkpoint auto-enables spec_decoding), and drop the previous
    // variant's forced-only features unless they're a plain default here.
    const oldForced = new Set(Object.keys(currentVariant?.default_modes || {}));
    const newForced = Object.keys(v.default_modes || {});
    const baseDefault = new Set(defaultFeaturesFor(updates.hardware || hwId, key));
    let nextFeatures = features.filter((f) => !oldForced.has(f) || newForced.includes(f) || baseDefault.has(f));
    for (const f of newForced) if (recipe.features?.[f] && !nextFeatures.includes(f)) nextFeatures.push(f);
    // Same-hardware switches may keep a preset active, so its opt-outs still apply.
    // A hardware switch activates a different preset through the existing effect.
    const keepPreset = key === variant && !updates.hardware;
    const nextPreset = presetKey ?? (!updates.hardware
      ? resolvePresetKey(recipe, hwId, activeStrategy, keepPreset ? presetPick : null, key) : null);
    const presetFeatures = presetSelect(recipe, nextPreset, keepPreset ? pointPick : null)?.features;
    nextFeatures = restoreVariantDefaults(nextFeatures, currentVariant, baseDefault, presetFeatures);
    if (nextFeatures.length !== features.length || nextFeatures.some((f, i) => f !== features[i])) {
      setFeatures(nextFeatures);
      saveRecipeState(recipe.hf_id, { features: nextFeatures });
    }
    updates.features = featuresToUrl(nextFeatures, updates.hardware || hwId, key, presetFeatures);
    // A variant-only link can imply different hardware after a manual edit.
    if (scopedVariants) updates.hardware = hwId;
    // One syncUrl call — two sequential calls each read the same stale
    // searchParams from this closure, so the second would clobber the first
    // (dropping variant= when selecting a Blackwell-only variant off Hopper).
    syncUrl(updates);
  };

  const selectHardware = (id) => {
    if ((activePoolPreset || scopedVariants) && id === hwId) return;
    const scopedSwitch = scopedVariants || recipe.meta?.supported_variants?.[id];
    // Apply per-hw opt-in delta: turn off features the new hw opts out of,
    // and turn back on features the old hw opted out of that the new hw doesn't.
    // Features explicitly in recipe.opt_in_features stay off either way.
    const oldHwOptIn = new Set(recipe.hardware_opt_in_features?.[hwId] || []);
    const newHwOptIn = new Set(recipe.hardware_opt_in_features?.[id] || []);
    const baseOptIn = new Set(recipe.opt_in_features || []);
    let next = features.filter((f) => !newHwOptIn.has(f));
    for (const f of oldHwOptIn) {
      if (!newHwOptIn.has(f) && !baseOptIn.has(f) && !next.includes(f)) next.push(f);
    }
    setHwId(id);
    setStrategyOverride("");
    const newProfile = taxonomy.hardware_profiles?.[id] || {};
    // A selected spec-mode may be gated to specific hardware (e.g. a DFlash
    // draft that only ships for Blackwell). If the new GPU doesn't support it,
    // fall back to the first mode that does so the command stays valid.
    let nextModes = featureModes;
    for (const k of featuredModeKeys) {
      const feat = recipe.features[k];
      const sel = nextModes[k];
      if (sel && feat.modes[sel] && !isModeSupported(feat.modes[sel], newProfile, id)) {
        const firstOk = Object.keys(feat.modes).find((mk) => isModeSupported(feat.modes[mk], newProfile, id));
        if (firstOk) nextModes = { ...nextModes, [k]: firstOk };
      }
    }
    if (nextModes !== featureModes) setFeatureModes(nextModes);
    const newScalable = isHardwareScalable(newProfile);
    // Drop a Mooncake pick when the new GPU is opted out by the recipe or
    // can't be clustered, so the URL doesn't pin a dead config.
    const kvOffloadOk = !activePoolPreset && !isAscendPoolOption(kvOffload) && (!compatibleKvStoreStrategies.includes(kvOffload) ||
      (newScalable && isKvStoreBrandSupported(newProfile) && isKvStoreSupported(kvOffload, id)));
    if (!kvOffloadOk) {
      setKvOffload("");
      // Full Mooncake sub-state reset, mirroring selectKvOffload("") — a
      // dropped pick must not leave instance count/index behind in state,
      // URL, or storage (they'd resurface on the next enable).
      setKvInstances(null);
      setKvInstanceIdx(0);
    }
    // On a hardware pill click, prefer its explicit variant over a generic
    // default when the URL has not pinned a checkpoint. Also retain the
    // existing fallback for genuinely incompatible hardware/VRAM.
    let activeVariant = currentVariant;
    // Folded into the single syncUrl below to avoid losing other query params.
    let variantUpdate;
    const needsFallback = scopedSwitch
      ? !!variantUnavailableReason(recipe, variant, id, newProfile)
      : !variantRunsOnHardware(newProfile, currentVariant, id);
    if (scopedSwitch && needsFallback) variantChosen.current = false;
    const linkedVariant = !variantChosen.current && (scopedSwitch || (!searchParams.get("variant") && variant === "default"))
      ? pickLinkedVariant(recipe, null, id, taxonomy.hardware_profiles)
      : null;
    if (needsFallback || (linkedVariant && linkedVariant !== variant)) {
      const fitting = linkedVariant && linkedVariant !== variant
        ? linkedVariant : pickFittingVariant(recipe, newProfile, id);
      if (fitting && fitting !== variant) {
        setVariant(fitting);
        variantUpdate = fitting;
        activeVariant = recipe.variants?.[fitting] || currentVariant;
        if (scopedSwitch && featuredModeKeys.length) {
          nextModes = variantDefaultModes(fitting, id);
          setFeatureModes(nextModes);
        }
      }
    }
    // Bump to multi-node if the new hardware can't fit single-node (otherwise
    // the Single-node pill shows crossed out but the command keeps rendering
    // the invalid single-node config). Bump back DOWN to single-node when the
    // new hardware comfortably fits and the recipe's default is a single-node
    // strategy — without this, switching from GB200 (which bumped to 2 nodes
    // because the model didn't fit a 4-GPU tray) to B300/GB300 would stay at
    // 2 nodes and pick the multi-node sibling. Tied to the click so a
    // deliberate Single-/Multi-node click afterwards still wins. Non-scalable
    // hardware never bumps — it's single-node by definition.
    const nextNodes = nodeCountForSelectionChange(
      recipe,
      strategies,
      newProfile,
      activeVariant,
      id,
      nodeCount,
      { supportsMultiNode, strategyOverride },
    );
    if (nextNodes !== null) setNodeCount(nextNodes);
    const nextPreset = id === hwId ? resolvePresetKey(recipe, id, activeStrategy, null, variantUpdate || variant) : null;
    const presetFeatures = presetSelect(recipe, nextPreset)?.features;
    next = restoreVariantDefaults(next, currentVariant, defaultFeaturesFor(id, variantUpdate || variant), presetFeatures);
    setFeatures(next);
    syncUrl({
      hardware: id,
      strategy: "",
      preset: "",
      point: "",
      ...(scopedSwitch && resetUnsupportedFrontend(activeVariant)),
      nodes: nextNodes === null ? undefined : nextNodes === 1 ? "" : String(nextNodes),
      features: featuresToUrl(next, id, variantUpdate || variant, presetFeatures),
      ...(nextModes !== featureModes ? { fmode: scopedSwitch && variantUpdate ? "" : featureModesToUrl(nextModes, variant) } : {}),
      ...(variantUpdate ? { variant: variantUpdate } : {}),
      ...(kvOffloadOk ? {} : { kv_offload: "", kv_instances: "", kv_instance: "" }),
    });
    savePreference("hardware", id);
    // Mirror the new state to per-recipe storage so a hardware switch
    // doesn't leave stale strategy/nodes/features cached for this recipe.
    saveRecipeState(recipe.hf_id, {
      strategy: undefined,
      nodes: nextNodes ?? nodeCount,
      features: next,
      ...(nextModes !== featureModes ? { featureModes: nextModes } : {}),
      ...(kvOffloadOk ? {} : { ...kvOffloadPreference(recipe), kvInstances: undefined }),
    });
  };

  // `preset` rides along when a Preset pill for another strategy triggers the
  // switch (see selectPreset); otherwise the pick is cleared.
  const selectStrategy = (s, { preset = "" } = {}) => {
    const updates = strategySelectionUpdate(recipe, activeServingStrategy, activePoolPreset, s, preset);
    if (!updates) return;
    setStrategyOverride(s);
    // Move the cluster to a count this strategy is offered at, or the pick is
    // dropped and the page silently stays put (a single_node_tp preset picked
    // while a saved 2-node count is active).
    const target = nodeCountForStrategyPick(recipe, strategies, s, nodeCount, perNode, hwId);
    const moveNodes = target !== nodeCount;
    if (moveNodes) setNodeCount(target);
    const leavePool = activePoolPreset && !isAscendPoolOption(updates.kv_offload);
    if (leavePool) {
      setKvOffload("");
      setPresetPick(preset || null);
      setPointPick(null);
    }
    syncUrl({ ...updates, ...(moveNodes && { nodes: target === 1 ? "" : String(target) }) });
    // Persisted per-recipe (keyed by hf_id), so picking TP here doesn't
    // affect any other recipe's default. Spec-decoding auto-enable for
    // latency strategies is handled by an effect below so it also fires
    // on initial mount when TP is the default recommendation.
    saveRecipeState(recipe.hf_id, {
      strategy: s || undefined, ...(moveNodes && { nodes: target }), ...(leavePool && kvOffloadPreference(recipe)),
    });
  };

  // "" = off · "simple"/"lmcache" = connector appended to the current serving
  // strategy · kv_store id = Mooncake composed around it (instances each run
  // the strategy's command behind the router). Node count is NOT touched —
  // the Nodes row keeps meaning "nodes per instance"; how many instances sit
  // behind the router is the separate Instances input below.
  const selectKvOffload = (v) => {
    const key = isAscendPoolOption(v) ? poolPresetForSelection(recipe, hwId, activeServingStrategy, variant, v, presetPick) : null;
    if (isAscendPoolOption(v) && !key) return;
    const clearStrategy = !!activePoolPreset && !key && !isStrategySupported(activeServingStrategy);
    if (key || activePoolPreset) {
      setPresetPick(key || "baseline");
      setPointPick(null);
      if (clearStrategy) setStrategyOverride("");
    }
    setKvOffload(v);
    // Off resets the Mooncake sub-state (instances count + rendered instance)
    // so the next enable starts from the topology's defaults instead of
    // resurrecting a count picked for a previous topology. Topology switches
    // (v = another kv_store id) deliberately keep an explicit count.
    if (!v) {
      setKvInstances(null);
      setKvInstanceIdx(0);
    }
    syncUrl({ kv_offload: v, ...(key || activePoolPreset ? { preset: key || "baseline", point: "", ...(clearStrategy && { strategy: "" }) } : {}), ...(v ? {} : { kv_instances: "", kv_instance: "" }) });
    saveRecipeState(recipe.hf_id, { ...kvOffloadPreference(recipe, v, key, clearStrategy), ...(v ? {} : { kvInstances: undefined }) });
  };

  // Mooncake instance count. The active topology's default stays out of the
  // URL and storage so switching topologies keeps following their defaults.
  const selectKvInstances = (n) => {
    const clamped = Math.max(1, Math.min(16, parseInt(n, 10) || 1));
    const topoDefault = strategies[activeKvOffload]?.default_instances || 2;
    setKvInstances(clamped === topoDefault ? null : clamped);
    const idxUpdate = kvInstanceIdx > clamped - 1 ? { kv_instance: "" } : {};
    if (kvInstanceIdx > clamped - 1) setKvInstanceIdx(0);
    syncUrl({ kv_instances: clamped === topoDefault ? "" : String(clamped), ...idxUpdate });
    saveRecipeState(recipe.hf_id, { kvInstances: clamped === topoDefault ? undefined : clamped });
  };

  const selectKvInstanceIdx = (i) => {
    // kvInstances is null while the count follows the topology default
    // (`null - 1` would clamp every pick to instance 1) — clamp against the
    // effective count instead.
    const count = kvInstances ?? (strategies[activeKvOffload]?.default_instances || 2);
    const clamped = Math.max(0, Math.min(count - 1, i));
    setKvInstanceIdx(clamped);
    syncUrl({ kv_instance: clamped === 0 ? "" : String(clamped) });
  };

  const selectNodes = (n) => {
    if (activePoolPreset && n === nodeCount) return;
    setNodeCount(n);
    setStrategyOverride("");
    if (activePoolPreset) {
      setPresetPick(null);
      setPointPick(null);
      setKvOffload("");
    }
    syncUrl({
      nodes: n === 1 ? "" : String(n), strategy: "",
      ...(activePoolPreset && { preset: "", point: "", kv_offload: "" }),
    });
    saveRecipeState(recipe.hf_id, { nodes: n, strategy: undefined, ...(activePoolPreset && kvOffloadPreference(recipe)) });
  };

  const setPdNodes = (role, n, stepping) => {
    const prefill = role === "prefill";
    let nodes = Math.max(1, Math.min(MAX_NODES, parseInt(n, 10) || 1));
    if (stepping && result[role]?.instanceTopology) {
      const pool = selection.pools[role];
      const direction = Math.sign(nodes - pool.nodes);
      const floor = nodesNeededFor(pool.parallelism, prefill ? prefillPerNode : decodePerNode);
      nodes = stepPdNodes(selection.pools, role, direction, floor, renderPools);
      if (nodes === pool.nodes) return;
    }
    (prefill ? setPdPrefillNodes : setPdDecodeNodes)(nodes);
    (prefill ? setPdPrefillRank : setPdDecodeRank)(0);
    syncUrl({
      [`${role}_nodes`]: nodes === pdDefaults[role] ? "" : String(nodes),
      [`${role}_rank`]: "",
    });
  };

  const setPdRank = (role, r) => {
    const clamped = Math.max(0, Math.min((result[role]?.nodes || 1) - 1, parseInt(r, 10) || 0));
    if (role === "prefill") {
      setPdPrefillRank(clamped);
      syncUrl({ prefill_rank: clamped === 0 ? "" : String(clamped) });
    } else {
      setPdDecodeRank(clamped);
      syncUrl({ decode_rank: clamped === 0 ? "" : String(clamped) });
    }
  };

  const selectPdInstance = (role, index) => {
    setPdInstancePicks((picks) => ({ ...picks, [role]: index }));
    syncUrl({ [`${role}_instance`]: index ? String(index) : "" });
  };

  // Switching a pool's parallelism changes what the rank/node index means
  // (DEP start-rank vs TP node-rank), so reset that pool's rank to 0.
  // Dynamo is brand-gated (strategy YAML `dynamo.brands`); on other hardware
  // the row shows vLLM Router active and synthesis ignores the pick.
  const dynamoOk = !hub?.unsupported_routers?.dynamo && isDynamoSupportedOnHardware(strategies.pd_cluster?.dynamo, hwProfile);
  const ascendVisible = hwProfile.brand === "Huawei";
  const lockedLayout = activePoolPreset?.pd_launch ? "pool" : instanceTransfer ? "instance" : pcpDeployment ? "PCP" : null;
  const layoutRouterReason = (router) => layoutRouters && !layoutRouters.includes(router)
    ? `The selected ${lockedLayout || "DP"} layout supports ${layoutRouters.map((r) => strategies.pd_cluster?.[r]?.display_name || "vLLM Router").join(" or ")}.` : null;
  const ascendReason = hub?.unsupported_routers?.ascend || ascendPdUnavailableReason(strategies[activeServingStrategy], hwProfile, pdSelect, "pd_router");
  const ascendConnectorReason = ascendPdUnavailableReason(strategies[activeServingStrategy], hwProfile, pdSelect, "pd_connector");
  const smgReason = hub?.unsupported_routers?.smg || smgUnsupportedReason(recipe, strategies.pd_cluster, {
    prefill: { parallelism: effPdPrefillPar }, decode: { parallelism: effPdDecodePar },
  }, activeKvOffload, pdTransport, hwProfile, hwId);
  const effPdRouter = result.pdRouter || (result.orchestrator === "smg" ? "smg" : result.orchestrator === "dynamo" ? "dynamo" : "vllm");
  const isSmgGrpc = result.orchestrator === "smg" && result.transport === "grpc";
  const selectPdRouter = (value) => {
    setPdRouter(value);
    syncUrl({ pd_router: value === "vllm" ? "" : value });
  };
  // PD Connector row: the connector synthesis actually rendered (a pick this
  // hardware or router can't run falls back to the default).
  const pdConnectors = strategies.pd_cluster?.connectors || {};
  const effPdConnector = result.kvConnector?.selected ?? null;
  const pdConnectorReason = (key) => (lockedLayout && key !== workerConnector && `The selected ${lockedLayout} layout uses ${pdConnectors[workerConnector]?.display_name || workerConnector}.`)
    || (key === "mooncake_ascend" && ascendConnectorReason)
    || pdConnectorUnavailableReason(pdConnectors[key], hwProfile, effPdRouter);
  const selectPdConnector = (key) => {
    const isDefault = pdConnectors[key]?.default;
    setPdConnector(isDefault ? null : key);
    syncUrl({ pd_connector: isDefault ? "" : key });
  };

  // Leaving the declared preset also leaves its Ascend-only choices. Synthesis
  // enforces this synchronously; clear stale state and URLs after the render.
  useEffect(() => {
    const updates = {};
    if (ascendReason && pdRouter === "ascend") {
      setPdRouter("vllm");
      updates.pd_router = "";
    }
    if (ascendConnectorReason && pdConnector === "mooncake_ascend") {
      setPdConnector(null);
      updates.pd_connector = "";
    }
    if (Object.keys(updates).length) syncUrl(updates);
  }, [ascendReason, ascendConnectorReason, pdRouter, pdConnector, syncUrl]);

  const setPdPar = (role, mode) => {
    if (!pdModes.includes(mode)) return;
    const isPrefill = role === "prefill";
    const cur = isPrefill ? pdPrefillNodes : pdDecodeNodes;
    // Grow this pool to the mode's GPU floor (DEP≥16) so the pick is valid.
    const nodes = sharedNode ? cur : Math.max(cur, nodesNeededFor(mode, isPrefill ? prefillPerNode : decodePerNode));
    (isPrefill ? setPdPrefillPar : setPdDecodePar)(mode);
    (isPrefill ? setPdPrefillRank : setPdDecodeRank)(0);
    if (nodes !== cur) (isPrefill ? setPdPrefillNodes : setPdDecodeNodes)(nodes);
    syncUrl({
      [`${role}_mode`]: mode === pdDefaultPar[role] ? "" : mode,
      [`${role}_rank`]: "",
      ...(nodes !== cur && { [`${role}_nodes`]: String(nodes) }),
    });
  };

  const toggleFeature = (f) => {
    // text_only (skip vision encoder) and encoder_parallel (DP the encoder)
    // are mutually exclusive — enabling one clears the other.
    const on = !features.includes(f);
    const next = on
      ? [...features.filter((x) => x !== FEATURE_MUTEX[f]), f]
      : features.filter((x) => x !== f);
    setFeatures(next);
    syncUrl({ features: featuresToUrl(next, hwId, variant) });
    saveRecipeState(recipe.hf_id, { features: next });
  };

  // Whether a feature's toggle can be used here, and the tooltip saying why
  // not. Synthesis applies the same gates, so the command agrees either way.
  const featureToggleState = (key, f) => {
    // Companion-backed features can't render their helper tab inside the
    // Mooncake deployment shell.
    const kvBlocked = kvInstancesActive && !!f?.companion?.command;
    const grpcBlocked = isSmgGrpc && key === "thinking_always_on";
    const hwBlocked = !isFeatureSupportedOnHardware(f, hwProfile, hwId);
    const allowed = isFeatureAllowedForStrategy(f, activeStrategy) && !kvBlocked && !grpcBlocked && !hwBlocked;
    const title = grpcBlocked ? "Set thinking_mode per request through chat_template_kwargs in gRPC mode."
      : !allowed
      ? hwBlocked
        ? `Not available on ${hwProfile?.display_name || "this hardware"}`
        : kvBlocked
        ? "Needs its companion process, which isn't rendered inside a Mooncake deployment — set KV Offload to Off to use it."
        : "Not available with this strategy"
      : f?.description;
    return { allowed, title };
  };

  // Pick a sub-mode for a single-select feature (spec_decoding → MTP/DFlash/…).
  const selectFeatureMode = (featureKey, modeKey) => {
    const next = { ...featureModes, [featureKey]: modeKey };
    setFeatureModes(next);
    syncUrl({ fmode: featureModesToUrl(next, variant) });
    saveRecipeState(recipe.hf_id, { featureModes: next });
  };

  // A DCP pick belongs to one hardware/variant/strategy: Off or a size chosen
  // on GB200 aggregated must not carry over to a PD topology with another
  // default. Skip the mount run so a shared ?dcp= link keeps its pick.
  const dcpScope = `${hwId}|${variant}|${activeStrategy}`;
  const prevDcpScope = useRef(dcpScope);
  useEffect(() => {
    if (prevDcpScope.current === dcpScope) return;
    prevDcpScope.current = dcpScope;
    setDcpSize(null);
    syncUrl({ dcp: "" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dcpScope]);

  const selectDcp = (size) => {
    setDcpSize(size);
    syncUrl({ dcp: size == null ? "" : String(size) });
  };

  const hasDcp = !!result?.dcp && (result.dcp.sizes.length > 0 || !!result.dcp.roleDefaults);
  const dcpPills = hasDcp && (
    <PillGroup>
      {result.dcp.roleDefaults && (
        <Pill active={result.dcp.selected === null} onClick={() => selectDcp(null)}
          title="Use the DCP setting declared for each role">
          Preset (P{result.dcp.roleDefaults.prefill || 1} / D{result.dcp.roleDefaults.decode || 1})
        </Pill>
      )}
      {[1, ...result.dcp.sizes].map((n) => (
        <Pill
          key={n}
          active={(n === 1 ? 0 : n) === result.dcp.selected}
          onClick={() => selectDcp(n === 1 && result.dcp.baseline === 0 ? null : n)}
          title={n === 1
            ? "No decode context parallelism"
            : result.dcp.pcp ? `Shard the decode KV cache ${n} ways`
            : `Shard the decode KV cache ${n} ways (divides TP ${[...new Set(result.dcp.tp)].join("/")})`}
        >
          {n === 1 ? "Off" : `DCP${n}`}
        </Pill>
      ))}
    </PillGroup>
  );

  // A preset belongs to one hardware + strategy; a pick made elsewhere falls
  // back to that pair's default, unless the switch came from picking a preset
  // of the new strategy (pendingPreset). Skip the mount run so ?preset= links
  // hold. State only: selectHardware / selectStrategy put `preset` into their
  // own syncUrl call (a second call here would read stale searchParams and
  // clobber theirs).
  const presetScope = `${hwId}|${activeStrategy}|${variant}`;
  const prevPresetScope = useRef(presetScope);
  const pendingPreset = useRef(null);
  useEffect(() => {
    if (prevPresetScope.current === presetScope) return;
    prevPresetScope.current = presetScope;
    setPresetPick(pendingPreset.current);
    setPointPick(null);
    pendingPreset.current = null;
  }, [presetScope]);

  // Every preset for this hardware, in YAML order: the Preset row offers all
  // of them, so presets on other strategies are discoverable. The order stays
  // fixed across strategy switches so a clicked pill doesn't jump.
  const hwPresets = useMemo(
    () => Object.entries(recipe.presets || {}).filter(([, p]) => p.hardware === hwId).map(([key, p]) => ({ key, ...p })),
    [recipe, hwId]
  );

  // Retain the current checkpoint when it qualifies. A variant-scoped preset
  // may otherwise switch to the first checkpoint allowed by both lists.
  const variantForPreset = (p) => {
    const key = !p?.variants?.length || p.variants.includes(variant)
      ? variant : presetVariantKey(recipe, p, hwProfile, hwId);
    if (scopedVariants && ["single_node", "multi_node"].includes(strategies[p?.strategy]?.deploy_type)
      && !presetNodeHint(recipe, hwId, key, hwProfile, strategies, p)) return null;
    return key;
  };

  // `via`: "row" (Preset row), "card" (Presets tab), for analytics.
  const selectPreset = (key, via = "row") => {
    const target = recipe.presets?.[key];
    const targetVariant = variantForPreset(target);
    if (!targetVariant) return;
    track("select_preset", { preset: key, via });
    const targetBackend = target?.select?.kv_offload;
    const poolUpdate = activePoolPreset || isAscendPoolOption(targetBackend) ? { kv_offload: isAscendPoolOption(targetBackend) ? targetBackend : "" } : {};
    if (poolUpdate.kv_offload !== undefined) {
      setKvOffload(poolUpdate.kv_offload);
      saveRecipeState(recipe.hf_id, kvOffloadPreference(recipe, poolUpdate.kv_offload, key));
    }
    const otherVariant = targetVariant !== variant ? targetVariant : null;
    const otherStrategy = target?.strategy && target.strategy !== activeStrategy ? target.strategy : null;
    if (otherVariant || otherStrategy) {
      // A preset of another variant and/or strategy: switch to it; the scope
      // reset picks it up (pendingPreset). Its default needs no pick.
      const pick = target.default ? null : key;
      pendingPreset.current = pick;
      if (isAscendPoolOption(targetBackend)) setPresetPick(pick);
      if (otherVariant) selectVariant(otherVariant, key);
      if (otherStrategy) selectStrategy(otherStrategy, { preset: pick ?? "" });
      else syncUrl({ preset: pick ?? "", point: "", ...poolUpdate });
      return;
    }
    const def = result?.preset?.options?.find((p) => p.default)?.key ?? "baseline";
    const next = key === def ? null : key;
    setPresetPick(next);
    setPointPick(null);
    syncUrl({ preset: next ?? "", point: "", ...poolUpdate });
  };

  const selectPoint = (key) => {
    if (key === selectedPoint) return;
    track("select_preset", { preset: `${result?.preset?.selected ?? "baseline"}@${key}`, via: "point" });
    const points = result?.preset?.point?.options || [];
    const def = (points.find((pt) => pt.default) || points[0])?.key;
    const next = key === def ? null : key;
    setPointPick(next);
    syncUrl({ point: next ?? "" });
  };

  // A preset card (Presets tab) asks for a preset. Same hardware: pick it
  // (selectPreset switches strategy if needed). Other hardware: switch first,
  // and pick once the switch has rendered, so strategy floors, node counts
  // and the preset's own default resolve against the new hardware. Declared
  // after the preset-scope reset effect so that effect can't clear the pick.
  const requestedPreset = useRef(null);
  const selectPresetRef = useRef(selectPreset);
  selectPresetRef.current = selectPreset;
  const selectHardwareRef = useRef(selectHardware);
  selectHardwareRef.current = selectHardware;
  useEffect(() => onPresetRequest(({ hfId, key }) => {
    const target = recipe.presets?.[key];
    if (hfId !== recipe.hf_id || !target) return;
    if (recipe.meta?.supported_variants?.[target.hardware]
      && !presetVariantKey(recipe, target, taxonomy.hardware_profiles[target.hardware], target.hardware)) return;
    if (target.hardware === hwIdRef.current) selectPresetRef.current(key, "card");
    else {
      requestedPreset.current = key;
      selectHardwareRef.current(target.hardware);
    }
  }), [recipe, taxonomy]);
  useEffect(() => {
    const key = requestedPreset.current;
    if (!key || recipe.presets?.[key]?.hardware !== hwId) return;
    requestedPreset.current = null;
    selectPreset(key, "card");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hwId]);

  // The preset (at its point) in effect implies builder choices — PD router,
  // frontend, features, DCP, KV offload (`select`). Apply them whenever it
  // becomes active: a pick, a point change, or landing on the hardware +
  // strategy of a default preset. On the first render, fields the URL set
  // explicitly stay as linked. Declared after the DCP / preset scope resets
  // so a switch's resets can't undo the preset's picks. Leaving the preset
  // (Baseline) keeps ordinary choices; Ascend PD requires the active declaration.
  const activeSelect = result?.preset?.select || null;
  const selectKey = result?.preset ? `${result.preset.selected}|${result.preset.point?.selected ?? ""}` : "";
  const appliedSelectKey = useRef(null);
  const urlAtMount = useRef(null);
  if (urlAtMount.current === null) urlAtMount.current = new URLSearchParams(searchParams.toString());
  useEffect(() => {
    if (appliedSelectKey.current === selectKey) return;
    const first = appliedSelectKey.current === null;
    appliedSelectKey.current = selectKey;
    if (!activeSelect) return;
    const linked = (param) => first && urlAtMount.current.get(param) != null;
    const updates = {};
    if (activeSelect.frontend && !linked("frontend")) {
      const f = resolveFrontend(recipe, activeSelect.frontend, taxonomy);
      setFrontend(f);
      updates.frontend = f;
    }
    if (activeSelect.pd_router && !linked("pd_router")) {
      setPdRouter(activeSelect.pd_router);
      updates.pd_router = activeSelect.pd_router === "vllm" ? "" : activeSelect.pd_router;
    }
    if (activeSelect.pd_connector && !linked("pd_connector")) {
      setPdConnector(activeSelect.pd_connector);
      updates.pd_connector = activeSelect.pd_connector;
    }
    if (activeSelect.features && !linked("features")) {
      let next = [...features];
      const modes = { ...featureModes };
      let modesChanged = false;
      for (const [f, v] of Object.entries(activeSelect.features)) {
        if (!recipe.features?.[f]) continue;
        if (v === false) next = next.filter((x) => x !== f);
        else {
          if (!next.includes(f)) next.push(f);
          if (typeof v === "string") { modes[f] = v; modesChanged = true; }
        }
      }
      setFeatures(next);
      updates.features = featuresToUrl(next, hwId, variant);
      if (modesChanged && !linked("fmode")) {
        setFeatureModes(modes);
        updates.fmode = featureModesToUrl(modes, variant);
      }
    }
    if (activeSelect.nodes !== undefined && !linked("nodes") && activeStrategy?.startsWith("multi_node_")) {
      const n = scopedVariants ? Math.max(activeSelect.nodes, nodesNeededFor(activeStrategy)) : activeSelect.nodes;
      setNodeCount(n);
      updates.nodes = String(n);
    }
    if (activeSelect.dcp !== undefined && !linked("dcp")) {
      setDcpSize(activeSelect.dcp);
      updates.dcp = String(activeSelect.dcp);
    }
    if (activeSelect.kv_offload !== undefined && !linked("kv_offload")) {
      const kv = pcpDeployment || activeSelect.kv_offload === false || activeSelect.kv_offload === "off" ? "" : activeSelect.kv_offload;
      setKvOffload(kv);
      updates.kv_offload = kv;
    }
    if (Object.keys(updates).length) syncUrl(updates);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectKey]);

  const toggleAdvanced = (id) => {
    const next = advanced.includes(id) ? advanced.filter((x) => x !== id) : [...advanced, id];
    setAdvanced(next);
    syncUrl({ advanced: next.length > 0 ? next.join(",") : "" });
  };

  const hubBenchPrefix = Object.entries(hub?.env || {}).map(([key, value]) => `${key}=${value} `).join("");
  const isPd = result.deployType === "pd_cluster";
  const isMultiNode = result.deployType === "multi_node";
  const isKvStore = result.deployType === "kv_store_lb";
  const modelId = resolveClientModelId(recipe, variant, result);
  const { hostKey: clientHostKey, portKey: clientPortKey, port: clientPort } = resolveClientTarget(result);

  // curl/bench target. PD / routed KV-store → router host:port; everyone else
  // (incl. single-instance Mooncake) → the vllm-serve node (head node for
  // multi-node TP). Defaults to localhost so the single-node demo case still
  // works copy-paste; user can fill the Cluster endpoints panel to point at a
  // real cluster.
  const clientHost = endpoints[clientHostKey] || "localhost";
  const clientPortStr = endpoints[clientPortKey] || clientPort;

  // Apply cluster-endpoint substitution to all rendered command/env strings.
  // Detection runs on the *un*substituted commands so the panel can list
  // every placeholder still pending a value.
  const placeholdersInUse = useMemo(() => {
    const texts = [];
    if (result.command) texts.push(result.command);
    for (const c of result.companions || []) texts.push(c.command);
    if (result.headCommand) texts.push(result.headCommand);
    if (result.workerCommand) texts.push(result.workerCommand);
    if (result.prefill?.command) texts.push(result.prefill.command);
    if (result.decode?.command) texts.push(result.decode.command);
    if (result.prefill?.instanceCount || result.decode?.instanceCount) {
      for (const role of ["prefill", "decode"]) {
        const { nodes, instanceCount = 1 } = result[role];
        for (let currentInstance = 0; currentInstance < instanceCount; currentInstance++) {
          for (let rank = 0; rank < nodes; rank++) texts.push(pdNodeHost(role, { nodes, currentInstance }, rank));
        }
      }
    }
    if (result.router?.command) texts.push(result.router.command);
    if (result.infra?.command) texts.push(result.infra.command);
    if (result.registration?.command) texts.push(result.registration.command);
    if (result.vllm?.command) texts.push(result.vllm.command);
    if (result.vllm?.workerCommand) texts.push(result.vllm.workerCommand);
    if (result.master?.command) texts.push(result.master.command);
    if (result.store?.command) texts.push(result.store.command);
    // Mooncake config JSONs carry placeholders too ($MOONCAKE_MASTER_IP,
    // $MOONCAKE_DEVICE_NAME) — scan them so the panel offers those fields.
    if (result.mooncakeConfig) texts.push(JSON.stringify(result.mooncakeConfig));
    if (result.store?.config) texts.push(JSON.stringify(result.store.config));
    // Mooncake composed into PD rides under result.mooncake.
    if (result.mooncake) {
      texts.push(result.mooncake.master.command);
      if (result.mooncake.store?.command) texts.push(result.mooncake.store.command);
      if (result.mooncake.store?.config) texts.push(JSON.stringify(result.mooncake.store.config));
      texts.push(JSON.stringify(result.mooncake.config));
    }
    for (const e of [result.env, result.prefill?.env, result.decode?.env, result.vllm?.env, result.router?.env]) {
      if (!e) continue;
      for (const v of Object.values(e)) if (typeof v === "string") texts.push(v);
    }
    return detectPlaceholdersAll(...texts);
  }, [result]);

  // Merge in sensible defaults for the curl/bench/router target so the
  // rendered command is paste-runnable even when the user hasn't filled
  // the Endpoints panel. User values from `endpoints` always win. Per-node
  // IPs ($PREFILL_NODE_N, $HEAD_IP) intentionally have NO default — they're
  // not generally localhost and a wrong default would mislead the reader.
  const effectiveEndpoints = useMemo(() => {
    const defaults = { [clientPortKey]: clientPort };
    if (!isMultiNode) defaults[clientHostKey] = "localhost";
    return { ...defaults, ...endpoints };
  }, [clientPortKey, clientPort, isMultiNode, clientHostKey, endpoints]);

  const displayedResult = useMemo(() => {
    if (result.deploymentError || result.pdLaunch || result.singleEnginePool) return result;
    const sub = (s) => substitute(s, effectiveEndpoints);
    if (result.deployType === "pd_cluster") {
      return {
        ...result,
        prefill: { ...result.prefill, command: sub(result.prefill.command), env: substituteEnv(result.prefill.env, effectiveEndpoints) },
        decode:  { ...result.decode,  command: sub(result.decode.command),  env: substituteEnv(result.decode.env,  effectiveEndpoints) },
        router:  { ...result.router,  command: sub(result.router.command), ...(result.router.dockerCommand ? { dockerCommand: sub(result.router.dockerCommand) } : {}), ...(result.router.env ? { env: substituteEnv(result.router.env, effectiveEndpoints) } : {}) },
        ...(result.infra ? { infra: { ...result.infra, command: sub(result.infra.command) } } : {}),
        ...(result.registration ? { registration: { ...result.registration, command: sub(result.registration.command) } } : {}),
        ...(result.mooncake ? {
          mooncake: {
            ...result.mooncake,
            master: { ...result.mooncake.master, command: sub(result.mooncake.master.command) },
            store: result.mooncake.store
              ? { ...result.mooncake.store, command: sub(result.mooncake.store.command), config: substituteEnv(result.mooncake.store.config, effectiveEndpoints) }
              : null,
            config: substituteEnv(result.mooncake.config, effectiveEndpoints),
          },
        } : {}),
      };
    }
    if (result.deployType === "kv_store_lb") {
      // The config objects get substituted too (flat maps, same shape as
      // env). Placeholders the user leaves unfilled stay literal here — the
      // configs render inside UNQUOTED heredocs, so the paster's shell
      // resolves them (exported value, or "" when unset — the auto-select
      // default for $MOONCAKE_DEVICE_NAME).
      return {
        ...result,
        vllm:   {
          ...result.vllm,
          command: sub(result.vllm.command),
          ...(result.vllm.workerCommand ? { workerCommand: sub(result.vllm.workerCommand) } : {}),
          ...(result.vllm.workerCommands
            ? { workerCommands: result.vllm.workerCommands.map(sub) }
            : {}),
          env: substituteEnv(result.vllm.env, effectiveEndpoints),
        },
        master: { ...result.master, command: sub(result.master.command) },
        store:  result.store
          ? { ...result.store, command: sub(result.store.command), config: substituteEnv(result.store.config, effectiveEndpoints) }
          : null,
        router: result.router
          ? { ...result.router, command: sub(result.router.command) }
          : null,
        mooncakeConfig: substituteEnv(result.mooncakeConfig, effectiveEndpoints),
      };
    }
    if (result.deployType === "multi_node") {
      return {
        ...result,
        headCommand:   sub(result.headCommand),
        workerCommand: sub(result.workerCommand),
        // Every follower rank needs the substitution too, not just rank 1.
        ...(result.workerCommands
          ? { workerCommands: result.workerCommands.map(sub) }
          : {}),
        env: substituteEnv(result.env, effectiveEndpoints),
      };
    }
    return {
      ...result,
      command: sub(result.command),
      env: substituteEnv(result.env, effectiveEndpoints),
      ...(result.companions
        ? { companions: result.companions.map((c) => ({ ...c, command: sub(c.command) })) }
        : {}),
    };
  }, [result, effectiveEndpoints]);

  // Brand-filter recipe dependencies against the currently-selected hardware.
  // `brand: NVIDIA | AMD | Intel` (or array) targets a single platform — entries
  // without `brand` are platform-agnostic and always render. Used for cross-
  // platform recipes (e.g. an omni recipe with separate NVIDIA / ROCm wheels)
  // so AMD users don't see CUDA-only steps and vice versa.
  const dependencies = useMemo(() => {
    const all = recipe.dependencies || [];
    const brand = hwProfile?.brand;
    const deps = all.filter((d) => {
      if (!d.brand) return true;
      const allowed = Array.isArray(d.brand) ? d.brand : [d.brand];
      return allowed.includes(brand);
    });
    // The active KV-offload option's runtime deps join the same extra-install
    // block — present only while selected, and required then (part of
    // Copy-all). A list-form `install` renders one entry per step, each with
    // its own note, like a recipe's `dependencies`. Mooncake's install is
    // brand-keyed in the kv_store YAML (CUDA wheel on NVIDIA, non-CUDA build
    // on AMD).
    const kvOpt = kvOffloadOptions[activeKvOffload];
    const kvInstall = kvOffloadInstallSteps(kvOpt);
    if (kvInstall.length) {
      const fallbackNote = `${kvOpt.display_name || activeKvOffload} — required by the selected KV Offload option`;
      for (const step of kvInstall) deps.push({ ...step, note: step.note || fallbackNote });
    } else if (isKvStoreActive) {
      const raw = strategies[activeKvOffload]?.vllm?.install;
      const cmd = raw && typeof raw === "object"
        ? (raw[brand === "AMD" ? "amd" : "nvidia"] || null)
        : (raw || null);
      if (cmd) {
        deps.push({
          note: "Mooncake transfer engine — required by MooncakeStoreConnector on every vLLM node",
          command: cmd,
        });
      }
    }
    // Dynamo PD: its pinned runtime wheels join the block while picked. Both
    // install tabs — the workers render pip-style even in Docker mode (the
    // vllm-openai entrypoint can't launch dynamo.vllm).
    if (result.orchestrator === "dynamo") {
      for (const step of result.dynamoInstall || []) {
        deps.push({ ...step, install_modes: ["pip", "docker"] });
      }
    }
    // The PD KV transfer connector's runtime (the vLLM images ship it).
    for (const step of result.kvConnector?.install || []) {
      deps.push({ ...step, install_modes: ["pip"] });
    }
    if (result.orchestrator === "smg") {
      if (result.workerInstall) deps.push({ command: result.workerInstall, note: "gRPC servicer — install on every prefill/decode node", install_modes: ["pip"] });
      deps.push({ command: result.router.install, note: "SMG — install on the router host", install_modes: ["pip"] });
      if (result.router.dockerInstall) {
        deps.push({ command: result.router.dockerInstall, note: "SMG — pull on the router host", install_modes: ["docker"] });
      }
    }
    const hubInstall = hubPipInstall(recipe, currentVariant, hwProfile, hwId, taxonomy);
    if (hubInstall) deps.push({ ...hubInstall, install_modes: ["pip"] });
    return deps;
  }, [kvOffloadOptions, activeKvOffload, isKvStoreActive, strategies, result.orchestrator, result.dynamoInstall, result.router?.install, result.router?.dockerInstall, result.workerInstall, result.kvConnector?.install, currentVariant, taxonomy, recipe, hwProfile, hwId]);

  // Status caption for the command block header.
  // Only `verified` is a positive signal worth surfacing; anything else
  // falls back to a neutral "vllm serve" label (treat as "assumed to work").
  // Verification covered the plain serving path — any KV Offload pick changes
  // the runtime (extra connector / whole deployment), so the badge yields to
  // the config summary (which names the option) rather than overclaim.
  const hwStatus = recipe.meta?.hardware?.[hwId]; // "verified" | undefined
  const hwFullName = hwProfile?.brand
    ? `${hwProfile.brand} ${hwProfile.display_name || hwId}`
    : (hwProfile?.display_name || hwId);
  const statusHeader = hwStatus === "verified" && !activeKvOffload && !["dynamo", "smg", "ascend-proxy"].includes(result.orchestrator) ? (
    <span className="text-[11px] font-medium text-green-500 inline-flex items-center gap-1.5">
      <span className="inline-block w-1.5 h-1.5 rounded-full bg-green-500" />
      Verified on {hwFullName}
    </span>
  ) : null;

  // Fallback header when hardware isn't verified: a one-line config summary
  // so the reader can eyeball "is this command set for what I want?" without
  // scrolling to the Hardware / Variant / Strategy pills below.
  // Format: `<hw> · <parallelism> · <precision>` — e.g. `H200 · TP=8 · BF16`,
  // `2× H200 · TP=16 · BF16`, `H200 · PD cluster · FP8`.
  const hwDisplay = hwProfile?.display_name || hwId;
  // For a Mooncake deployment the node count is instances × nodes-per-instance
  // (nodeCount alone would understate a 4-instance cluster as "H200").
  const kvTotalNodes = result.deployType === "kv_store_lb"
    ? (result.instances || 1) * (result.nodeCount || 1)
    : null;
  // TPU pods are sized in chips and devices (a v7x chip = 2 TensorCore
  // devices), so a multi-host TPU header leads with the chip count:
  // "16x TPU7x (4 nodes, 32 devices)".
  const chipsPerNode = hwProfile?.chips_per_node;
  const tpuHwPart = nodeCount > 1 && chipsPerNode
    ? `${nodeCount * chipsPerNode}x ${hwDisplay} (${nodeCount} nodes, ${nodeCount * (hwProfile.gpu_count || 8)} devices)`
    : null;
  const hwPart = sharedNode ? hwDisplay : pdHasInstances ? `${pdTotalNodes}× ${hwDisplay}` : tpuHwPart || (kvTotalNodes
    ? (kvTotalNodes > 1 ? `${kvTotalNodes}× ${hwDisplay}` : hwDisplay)
    : nodeCount > 1 ? `${nodeCount}× ${hwDisplay}` : hwDisplay);
  // The serving strategy always names the parallelism — under Mooncake the
  // instances still run it (composition), so it never disappears from the
  // summary; the KV layer rides along as a suffix.
  const strategyPart = result.deployType === "pd_cluster"
    ? (sharedNode ? "PD on one shared node" : "PD cluster")
    : result.instanceTopology ? formatInstanceTopology(result.instanceTopology)
    : result.pcp > 1 ? `TP=${result.tp} · PCP=${result.pcp}`
    : result.deployType === "multi_node" || (result.deployType === "kv_store_lb" && nodeCount > 1)
      ? (strategies[activeStrategy]?.display_name || activeStrategy)
      : effectiveTp
        ? `TP=${effectiveTp}`
        : (strategies[activeStrategy]?.display_name || activeStrategy);
  const precisionPart = currentVariant.precision?.toUpperCase();
  const configSummary = [hwPart, strategyPart, precisionPart].filter(Boolean).join(" · ")
    + (kvOffloadOptions[activeKvOffload]
        // Grouped members read "Offloading (CPU + Filesystem)".
        ? activeKvGroup
          ? ` · ${kvOffloadGroups[activeKvGroup]?.label || activeKvGroup} (${kvOffloadOptions[activeKvOffload].label || kvOffloadOptions[activeKvOffload].display_name})`
          : ` · ${kvOffloadOptions[activeKvOffload].display_name || activeKvOffload}`
        : isKvStoreActive
          ? ` · Mooncake (${(strategies[activeKvOffload]?.label || "").split(" ")[0] || "KV Store"})`
          : "");

  // Upstream images ship CUDA 13 as the base; CUDA 12.9 is the legacy
  // alternate, published as a `-cu129` tag only up to v0.32.0 (nightly and
  // 0.33.0+ are cu130-only — `cu129DockerImage` knows which tags have one).
  const altCudaSuffix = "cu129";
  const installMinVersion = maxVersion(recipe.model?.min_vllm_version, currentVariant.min_vllm_version);

  // A preset's engine image pins this GPU's docker command (an exact
  // variant × GPU image, which computeDockerMeta already prefers).
  const presetImage = result?.preset?.image?.vllm || null;
  const dockerMeta = useMemo(() => {
    let meta;
    try {
      meta = computeDockerMeta(recipe, currentVariant, hwProfile, hwId, taxonomy, presetImage);
    } catch (error) {
      if (!(error instanceof AscendMountConflictError)) throw error;
      return { isNpu: true, dockerEnabled: false, mountError: error.message };
    }
    if (!meta.image || meta.brandKey !== "nvidia") return meta;

    // Explicit CUDA map (e.g. `{cu129: ..., cu130: ...}`) — pick the matching
    // tag and skip auto-suffix. "default" resolves to cu130 (the upstream
    // baseline today). If the chosen variant is missing, fall through to
    // whichever key is present.
    if (meta.cudaMap) {
      const baseCuda = "cu130";
      const wanted = dockerCudaVariant === "default" ? baseCuda : dockerCudaVariant;
      const picked = meta.cudaMap[wanted] || meta.cudaMap[baseCuda] || meta.cudaMap.cu129 || meta.cudaMap.cu130;
      return { ...meta, image: picked || meta.image };
    }

    // Plain tag — swap in its CUDA 12.9 counterpart when the user picks the
    // alt variant and one is published.
    const cu129Image = cu129DockerImage(meta.image, installMinVersion);
    if (dockerCudaVariant === altCudaSuffix && cu129Image) {
      return { ...meta, image: cu129Image, vllmVersion: undefined, cu129Image };
    }
    return { ...meta, cu129Image };
  }, [recipe, currentVariant, presetImage, hwProfile, hwId, taxonomy, dockerCudaVariant, altCudaSuffix, installMinVersion]);

  // `installMode` carries the user's tab choice; `effectiveInstallMode` folds
  // in constraints that would hide a tab entirely (pip: recipe opt-out or TPU
  // hardware; docker: recipe opt-out). This way switching to TPU flips both
  // the Install tab *and* the rendered command block to docker — they stay
  // in sync without requiring the user to re-click.
  // A hardware profile can declare that an install path doesn't exist there:
  // DGX Spark runs DeepSeek-V4-Flash only from the Spark build's image, so the
  // official wheel cannot run the args this hardware generates and the pip tab
  // would hand out a command that aborts on startup. Declared in the same
  // per-GPU override block that pins `docker_image`.
  const hwInstall = hardwareInstall(recipe, currentVariant, hwProfile, hwId);
  const pipEffectivelyHidden = !isPipInstallAvailable(recipe, currentVariant, hwProfile, hwId);
  // A KV Offload option that isn't in any published vLLM image (`docker:
  // false`, e.g. IAXL's source build) pins the pip path while it's active.
  const dockerEffectivelyHidden = !dockerMeta.dockerEnabled
    || kvOffloadOptions[activeKvOffload]?.docker === false;
  const effectiveInstallMode =
    pipEffectivelyHidden && dockerEffectivelyHidden
      ? "pip"
      : installMode === "pip" && pipEffectivelyHidden
      ? "docker"
      : installMode === "docker" && dockerEffectivelyHidden
        ? "pip"
        : installMode;
  // Shown with the command: the GPU's hardware note and the `notes` whose
  // `when` matches this selection (server-rendered Markdown, from the page).
  // Matching troubleshooting is flagged on the Troubleshooting tab instead.
  const commandNote = useMemo(() => {
    const sel = { hwId, strategy: activeStrategy, variant, features: activeFeatures };
    const hw = taxonomy.hardware_profiles || {};
    const notes = contextNotes.filter((n) => whenMatches(n.when, sel, hw));
    const hardware = recipe.hardware_notes?.[hwId] || null;
    return hardware || notes.length ? { hardware, notes } : null;
  }, [recipe, hwId, activeStrategy, variant, activeFeatures, taxonomy, contextNotes]);

  // The extra-install block is pip-scoped by default: nearly every recipe's
  // dependencies are pip installs the Docker image already bundles, so repeating
  // them beside `docker run` is noise. Absent `install_modes` therefore means
  // `[pip]`, which is why existing recipes are untouched. A HOST-side
  // prerequisite is the exception — a gated checkpoint that `hf download` must
  // place on disk before the bind mount can see it — and opts in with
  // `install_modes: [pip, docker]`.
  const modeDependencies = dependencies.filter((d) => {
    const modes = d.install_modes;
    if (!Array.isArray(modes) || modes.length === 0) return effectiveInstallMode !== "docker";
    return modes.includes(effectiveInstallMode === "docker" ? "docker" : "pip");
  });

  // Omni recipes serve via `vllm serve <model> --omni`. The command shape is
  // simpler than the regular path (no strategy / multi-node / pd), but the
  // surrounding affordances (Install tabs, Hardware pills, Variant pills) all
  // still apply. Plus a Task pill row that swaps endpoint + curl body — and,
  // for multi-checkpoint families like Wan2.2, the served model_id too.
  const isOmni = (recipe.meta?.tasks || []).includes("omni");
  if (isOmni) {
    const omniVariants = Object.entries(recipe.variants || {});
    const showOmniVariants = omniVariants.length > 1;
    const hardwareState = (id, p) => {
      const precisionOk = isPrecisionCompatible(p, currentVariant);
      const variantHardwareOk = isVariantHardwareSupported(currentVariant, id, p);
      const status = recipe.meta?.hardware?.[id];
      const isUnsupported = status === "unsupported";
      const scoped = scopedVariants || recipe.meta?.supported_variants?.[id];
      const disabled = isUnsupported || (scoped
        ? !pickFittingVariant(recipe, p, id)
        : !precisionOk || !variantHardwareOk);
      return { precisionOk, variantHardwareOk, status, isUnsupported, scoped, disabled };
    };
    const hardwareChoices = hwByBrand.map(([brand, profiles]) => [
      brand, groupGpuCounts(profiles, hwId, hwProfile.gpu_count, (id, p) => !hardwareState(id, p).disabled),
    ]);
    const counts = hardwareChoices.flatMap(([, groups]) => groups)
      .find(({ target }) => target[0] === hwId)?.choices || [];

    const grouped = hardwareChoices.some(([, groups]) => groups.some(({ choices }) => choices.length > 1));
    const brandTargets = hardwareChoices.map(([brand, groups]) => {
      const available = groups.find(({ target: [id, p] }) => !hardwareState(id, p).disabled);
      return [brand, available?.target[0]];
    });
    const recommended = recipe.meta?.default_variant?.[hwId];

    const omniTaskAxes = Array.isArray(recipe.omni?.task_axes)
      ? recipe.omni.task_axes.filter((axis) => axis?.id && Array.isArray(axis.options))
      : [];
    const showOmniTaskAxes = omniTasks.length > 1 && omniTaskAxes.length > 0;
    const showOmniTaskRow = omniTasks.length > 1 && !showOmniTaskAxes;
    const activeTaskBase = omniTasks.find((t) => t.key === omniTask) || omniTasks[0] || null;
    const activeTask = resolveOmniTaskForHardware(activeTaskBase, hwId);

    const taskForAxisOption = (axisId, optionId) => omniTasks.find((task) =>
      omniTaskAxes.every((axis) =>
        task.axes?.[axis.id]
          === (axis.id === axisId ? optionId : activeTaskBase?.axes?.[axis.id])
      )
    );

    // Render the `vllm serve --omni` command via the shared omni resolver.
    // Falls back to a stub when the recipe has no omni.tasks declared yet
    // (legacy omni-tagged recipes that haven't been migrated).
    const omniRendered = activeTask
      ? resolveOmniCommand(recipe, variant, activeTask, hwProfile, hwId)
      : {
          command: `${recipe.omni?.serve_binary || "vllm serve"} ${currentVariant.model_id || recipe.model?.model_id || "model"} --omni`,
          env: {},
          modelId: currentVariant.model_id || recipe.model?.model_id || "model",
        };
    const omniSubbedCommand = substitute(omniRendered.command, effectiveEndpoints);
    const omniSubbedEnv = substituteEnv(omniRendered.env, effectiveEndpoints);

    const { verifyCmd: omniCurl, benchCmd: omniClientBench } = resolveClientCommands({
      argv: omniRendered.argv,
      modelId: omniRendered.modelId,
      host: clientHost,
      port: clientPortStr,
      endpoints: effectiveEndpoints,
      omniTask: activeTask,
    });

    const omniBench = activeTask?.benchmark || (omniClientBench && hubBenchPrefix + omniClientBench);

    // Recompute placeholders against the omni command set rather than the
    // (unused-here) `result` from resolveCommand.
    const omniPlaceholders = detectPlaceholdersAll(
      omniRendered.command,
      omniCurl,
      omniBench,
      ...Object.values(omniRendered.env || {}).filter((v) => typeof v === "string"),
    );

    const omniEndpointsControls = (
      <EndpointsPopoverButton
        clientHostKey="VLLM_HOST"
        clientPortKey="VLLM_PORT"
        clientPortHint="8000"
        placeholders={omniPlaceholders}
        endpoints={endpoints}
        onChange={updateEndpoint}
        onReset={resetEndpoints}
      />
    );

    // Config caption: hw · task · precision. Same shape as the non-omni
    // summary so the command-card header reads consistently across recipes.
    const omniConfigSummary = [
      hwProfile?.display_name || hwId,
      activeTask?.label,
      currentVariant.precision?.toUpperCase(),
    ].filter(Boolean).join(" · ");

    const launchPanel = (
      <div
        className={`rounded-2xl overflow-hidden bg-[var(--command-bg)] border border-border transition-shadow ${changed ? "ring-2 ring-vllm-blue/30" : ""}`}
      >
        <SingleCommandBlock
          command={omniSubbedCommand}
          env={omniSubbedEnv}
          verifyCmd={omniCurl}
          benchCmd={omniBench}
          collapsible={grouped}
          statusHeader={grouped ? (
            <span className="flex flex-wrap items-center gap-2 text-xs text-[var(--command-fg)]">
              <strong>{counts.length > 1 ? `${hwProfile.gpu_count} × ${hwProfile.gpu_model}` : hwProfile.display_name}</strong>
              {currentVariant.label || currentVariant.precision?.toUpperCase()}
              {statusHeader && variant === recommended && (
                <span className="text-green-700 dark:text-green-400">Verified</span>
              )}
            </span>
          ) : statusHeader}
          installMode={effectiveInstallMode}
          dockerMeta={dockerMeta}
          configSummary={omniConfigSummary}
          endpointsControls={omniEndpointsControls}
          commandNote={commandNote}
          onCopy={trackCommandCopy}
        />
      </div>
    );

    return (
      <TooltipProvider>
        <div className="space-y-4" onClickCapture={keepClickedRowInPlace}>
          <InstallBlock
            recipe={recipe}
            variant={currentVariant}
            dockerMeta={dockerMeta}
            installMode={effectiveInstallMode}
            setInstallMode={setInstallMode}
            dockerCudaVariant={dockerCudaVariant}
            setDockerCudaVariant={setDockerCudaVariant}
            altCudaSuffix={altCudaSuffix}
            hwInstall={hwInstall}
          />

          {modeDependencies.length > 0 && (
            <DependenciesBlock deps={modeDependencies} />
          )}

          {!grouped && launchPanel}
          <div className="rounded-xl border border-border divide-y divide-border">
            <ConfigRow label="Hardware">
              <div className={grouped ? "flex flex-wrap items-start gap-2" : "space-y-1.5"}>
                {grouped && brandTargets.length > 1 && (
                  <select
                    aria-label="Hardware vendor"
                    className="rounded-md border border-border bg-background px-2 py-1 text-xs font-medium"
                    value={hwProfile.brand || "Other"}
                    onChange={(event) => selectHardware(brandTargets.find(([brand]) => brand === event.target.value)[1])}
                  >
                    {brandTargets.map(([brand, id]) => (
                      <option key={brand} disabled={!id}>{brand}</option>
                    ))}
                  </select>
                )}
                {hardwareChoices.filter(([brand]) => !grouped || brand === (hwProfile.brand || "Other")).map(([brand, profiles]) => (
                  <div key={brand} className={grouped ? "flex-1 min-w-48" : "flex flex-wrap items-center gap-2"}>
                    {!grouped && <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground/70 w-14 shrink-0">
                      {brand}
                    </span>}
                    <PillGroup>
                      {profiles.map(({ target: [id, p], choices }) => {
                        const { precisionOk, variantHardwareOk, status, isUnsupported, scoped, disabled } = hardwareState(id, p);
                        const verifiedNote = status === "verified"
                          ? "\n\nVerified — author has tested this hardware end-to-end"
                          : "";
                        const reason = scoped
                          ? disabled ? `No variant of this model runs on ${p.display_name}.` : `${p.description}${verifiedNote}`
                          : !variantHardwareOk
                          ? `${currentVariant.precision?.toUpperCase()} is only supported on ${(currentVariant.supported_hardware || []).map((hw) => hardwareSelectorLabel(hw, taxonomy.hardware_profiles)).join(", ")}`
                          : !precisionOk
                          ? `${currentVariant.precision?.toUpperCase()} requires NVIDIA Blackwell or newer`
                          : isUnsupported
                            ? `Not yet supported on ${p.display_name} — this model doesn't run here today, may be enabled in a future release`
                            : `${p.description}${verifiedNote}`;
                        return (
                          <Pill
                            key={p.gpu_model || id}
                            pressed={hwId === id}
                            active={hwId === id}
                            disabled={disabled}
                            onClick={() => !disabled && selectHardware(id)}
                            title={reason}
                          >
                            <HwStatusDot status={status} />
                            <span className="font-semibold">{choices.length > 1 ? p.gpu_model : p.display_name}</span>
                            {!grouped && !p.unified_memory && p.vram_gb > 0 && p.gpu_count > 0 && (
                              <span className="text-muted-foreground ml-1.5 font-mono">
                                {Math.round(p.vram_gb / p.gpu_count)}G/{acceleratorUnit(p)}
                              </span>
                            )}
                          </Pill>
                        );
                      })}
                    </PillGroup>
                  </div>
                ))}
              </div>
            </ConfigRow>

            {counts.length > 1 && (
              <ConfigRow label="GPU count">
                <PillGroup>
                  {counts.map(([id, p]) => (
                    <Pill
                      key={id}
                      active={hwId === id}
                      pressed={hwId === id}
                      disabled={hardwareState(id, p).disabled}
                      onClick={() => selectHardware(id)}
                      title={p.description}
                    >
                      {p.gpu_count}
                    </Pill>
                  ))}
                  {hwProfile.vram_gb > 0 && !hwProfile.unified_memory && (
                    <span className="self-center text-xs text-muted-foreground ml-2">
                      {Math.round(hwProfile.vram_gb / hwProfile.gpu_count)} GB per GPU
                    </span>
                  )}
                </PillGroup>
              </ConfigRow>
            )}

            {showOmniVariants && (
              <ConfigRow
                label={recipe.omni?.variant_label || "Variant"}
                hint={recipe.omni?.variant_hint || "VRAM shown is the minimum to LOAD the model (weights + runtime overhead). vLLM-Omni inference may need more for activations and intermediate tensors."}
              >
                <PillGroup>
                  {omniVariants.map(([key, v]) => {
                    const reason = scopedVariants && variantUnavailableReason(recipe, key, hwId, hwProfile);
                    const budget = variantVramMinimumGb(v, hwId);
                    const compatible = !reason && variantRunsOnHardware(hwProfile, v, hwId);
                    if (grouped && scopedVariants && !compatible) return null;
                    return (
                      <Pill
                        key={key}
                        pressed={variant === key}
                        active={variant === key}
                        disabled={!compatible}
                        onClick={() => compatible && selectVariant(key)}
                        title={compatible
                          ? [v.description, "VRAM budget of " + budget + " GB."].filter(Boolean).join("\n\n")
                          : reason || "Unavailable on the selected hardware."
                        }
                      >
                        <span className="font-mono font-semibold">{(v.label || v.precision)?.toUpperCase()}</span>
                        {grouped && key === recommended && (
                          <span className="ml-1.5 text-blue-700 dark:text-blue-300">Recommended</span>
                        )}
                        {!grouped && <span className="text-muted-foreground ml-1.5 font-mono">{budget} GB</span>}
                      </Pill>
                    );
                  })}
                </PillGroup>
              </ConfigRow>
            )}

            {showOmniTaskRow && (
              <ConfigRow
                label={recipe.omni?.task_label || "Task"}
                hint={recipe.omni?.task_hint || "Each task picks a vllm-omni handler endpoint and example payload. For multi-checkpoint families (Wan2.2 T2V/I2V/TI2V) the task also swaps the served model_id."}
              >
                <PillGroup>
                  {omniTasks.map((task) => {
                    const t = resolveOmniTaskForHardware(task, hwId);
                    return (
                      <Pill
                        key={t.key}
                        active={activeTask?.key === t.key}
                        onClick={() => selectOmniTask(t.key)}
                        title={[t.description, `Endpoint: ${t.endpoint}`].filter(Boolean).join("\n\n")}
                      >
                        <span className="font-semibold">{t.label}</span>
                        {t.vramMinimumGb && (
                          <span className="text-muted-foreground ml-1.5 font-mono">{t.vramMinimumGb} GB</span>
                        )}
                      </Pill>
                    );
                  })}
                </PillGroup>
                {activeTask?.description && (
                  <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                    {activeTask.description}
                  </p>
                )}
              </ConfigRow>
            )}

            {showOmniTaskAxes && omniTaskAxes.map((axis) => (
              <ConfigRow
                key={axis.id}
                label={axis.label || axis.id}
                hint={axis.hint}
              >
                <PillGroup>
                  {axis.options.map((option) => {
                    const matchingTask = taskForAxisOption(axis.id, option.id);
                    const disabled = !matchingTask;
                    return (
                      <Pill
                        key={option.id}
                        active={activeTaskBase?.axes?.[axis.id] === option.id}
                        disabled={disabled}
                        onClick={() => !disabled && selectOmniTask(matchingTask.key)}
                        title={disabled ? "This combination is not available." : option.description}
                      >
                        <span className="font-semibold">{option.label || option.id}</span>
                      </Pill>
                    );
                  })}
                </PillGroup>
                {axis.id === omniTaskAxes[omniTaskAxes.length - 1]?.id && (
                  <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                    {activeTask?.description}
                    {activeTask?.vramMinimumGb && (
                      <span className="ml-1.5 font-mono">Minimum {activeTask.vramMinimumGb} GB VRAM.</span>
                    )}
                  </p>
                )}
              </ConfigRow>
            ))}
          </div>

          {grouped && launchPanel}
        </div>
      </TooltipProvider>
    );
  }

  const poolClient = result.pdLaunch && poolClients(recipe, result, poolInputs);
  const { verifyCmd, benchCmd: clientBenchCmd } = poolClient ? {
    verifyCmd: poolClient.verify_command,
    benchCmd: poolClient.benchmark_command,
  } : resolveClientCommands({
    client: recipe.client,
    argv: engineArgv ?? result.headArgv ?? result.decode?.argv ?? result.vllm?.argv,
    prefillArgv: result.prefill?.argv,
    endpoints: effectiveEndpoints,
    tasks: recipe.meta?.tasks,
    modelId,
    host: clientHost,
    port: clientPortStr,
  });
  const benchCmd = clientBenchCmd && hubBenchPrefix + clientBenchCmd;

  return (
    <TooltipProvider>
      <div className="space-y-4" onClickCapture={keepClickedRowInPlace}>
        {/* ── Install (tabs: pip / docker — mirrors the command-card mode toggle
          so switching from either place keeps them in sync). */}
        {!poolLayout && <InstallBlock
          recipe={recipe}
          variant={currentVariant}
          dockerMeta={dockerMeta}
          installMode={effectiveInstallMode}
          setInstallMode={setInstallMode}
          dockerCudaVariant={dockerCudaVariant}
          setDockerCudaVariant={setDockerCudaVariant}
          altCudaSuffix={altCudaSuffix}
          extraMinVersion={isKvStoreActive ? strategies[activeKvOffload]?.min_vllm_version : null}
          hwInstall={hwInstall}
          dockerHidden={dockerEffectivelyHidden}
        />}

        {/* ── Dependencies / extra install ──
            Hidden in docker mode: today every entry is a host-level
            `pip install` / `bash install_*.sh`, which doesn't apply when
            vLLM ships as a container image. Revisit if a dep ever needs
            to run inside the container. */}
        {!poolLayout && modeDependencies.length > 0 && (
          <DependenciesBlock deps={modeDependencies} />
        )}

        {/* ── VRAM shortfall warning (single-node only) ── */}
        {!result.pdLaunch && vramShortfall && (
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[12px] leading-snug flex items-start gap-2">
            <span aria-hidden="true" className="text-amber-500 mt-px">⚠</span>
            <div className="text-foreground/90">
              <span className="font-semibold text-amber-600 dark:text-amber-400">Insufficient VRAM for single-node: </span>
              {vramShortfall.hwName} provides {vramShortfall.gpuCount}×
              {Math.round(vramShortfall.availGb / vramShortfall.gpuCount)}G = {vramShortfall.availGb}GB,
              but this variant needs at least {vramShortfall.needGb}GB for weights alone
              (KV cache requires more).{" "}
              <span className="text-muted-foreground">Switch to a higher-memory GPU, use multi-node TP, or lower <code className="font-mono text-[11px] px-1 py-px rounded bg-muted/50">--max-model-len</code> to shrink the KV cache footprint.</span>
            </div>
          </div>
        )}

        {/* ── Command output ── */}
        {(() => {
          const endpointsControls = (
            <EndpointsPopoverButton
              clientHostKey={clientHostKey}
              clientPortKey={clientPortKey}
              clientPortHint={clientPort}
              placeholders={placeholdersInUse}
              poolLayout={poolLayout}
              endpoints={poolLayout ? siteBindings[presetPick] || {} : endpoints}
              onChange={updateEndpoint}
              onApplyBindings={(values) => {
                try {
                  const bound = resolveSelection(recipe, new URLSearchParams(shareQuery), strategies, taxonomy, { poolInputs: values });
                  if (!(bound.rendering?.pd_launch || bound.rendering?.single_engine_pool)) return "These values cannot be used with this preset.";
                } catch (error) {
                  return error.message;
                }
                setSiteBindings((before) => ({ ...before, [presetPick]: values }));
              }}
              onReset={poolLayout ? () => setSiteBindings((before) => ({ ...before, [presetPick]: {} })) : resetEndpoints}
            />
          );
          const output = (
        <div
          className={`rounded-2xl overflow-hidden bg-[var(--command-bg)] border border-border transition-shadow ${changed ? "ring-2 ring-vllm-blue/30" : ""
            }`}
        >
          {result.deploymentError || dockerMeta.mountError ? (
            <p role="alert" className="px-4 py-5 text-sm text-amber-600">{result.deploymentError || dockerMeta.mountError}</p>
          ) : isPd ? (
            <PdClusterBlock
              key={result.pdLaunch ? selectedPreset : undefined}
              result={displayedResult}
              verifyCmd={verifyCmd}
              benchCmd={benchCmd}
              statusHeader={statusHeader}
              onRankChange={setPdRank}
              onInstanceChange={selectPdInstance}
              onPoolModeChange={(mode) => {
                setPoolMode(mode);
                syncUrl({ pool_mode: mode, preset: selectedPreset });
              }}
              installMode={effectiveInstallMode}
              dockerMeta={dockerMeta}
              configSummary={configSummary}
              endpointsControls={endpointsControls}
              commandNote={commandNote}
              onCopy={trackCommandCopy}
            />
          ) : isKvStore ? (
            <KvStoreLbBlock
              result={displayedResult}
              verifyCmd={verifyCmd}
              benchCmd={benchCmd}
              statusHeader={statusHeader}
              onInstanceChange={selectKvInstanceIdx}
              installMode={effectiveInstallMode}
              dockerMeta={dockerMeta}
              configSummary={configSummary}
              endpointsControls={endpointsControls}
              commandNote={commandNote}
              onCopy={trackCommandCopy}
            />
          ) : isMultiNode ? (
            <MultiNodeBlock
              result={displayedResult}
              verifyCmd={verifyCmd}
              benchCmd={benchCmd}
              statusHeader={statusHeader}
              installMode={effectiveInstallMode}
              dockerMeta={dockerMeta}
              configSummary={configSummary}
              endpointsControls={endpointsControls}
              commandNote={commandNote}
              onCopy={trackCommandCopy}
            />
          ) : (
            <SingleCommandBlock
              command={displayedResult.command}
              pool={displayedResult.singleEnginePool}
              env={displayedResult.env}
              setup={displayedResult.setup}
              companions={displayedResult.companions}
              verifyCmd={verifyCmd}
              benchCmd={benchCmd}
              statusHeader={statusHeader}
              installMode={effectiveInstallMode}
              dockerMeta={dockerMeta}
              configSummary={configSummary}
              endpointsControls={endpointsControls}
              commandNote={commandNote}
              onCopy={trackCommandCopy}
            />
          )}
        </div>
          );
          return dockerMeta.isNpu
            ? <AscendCommandBoundary selection={shareQuery + "|" + effectiveInstallMode}>{output}</AscendCommandBoundary>
            : output;
        })()}

        {/* ── Configuration ── */}
        <div className="rounded-xl border border-border divide-y divide-border">
          {/* Hardware (first — user's fixed constraint, grouped by brand) */}
          <ConfigRow label="Hardware">
            <div className="space-y-1.5">
              {hwByBrand.map(([brand, profiles]) => (
                <div key={brand} className="flex flex-wrap items-center gap-2">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground/70 w-14 shrink-0">
                    {brand}
                  </span>
                  <PillGroup>
                    {profiles.map(([id, p]) => {
                      const precisionOk = isPrecisionCompatible(p, currentVariant);
                      const variantHardwareOk = isVariantHardwareSupported(currentVariant, id, p);
                      // Only `verified` carries a label; everything else = silent default.
                      // `unsupported` = author opt-out for this model; disables the pill.
                      const status = recipe.meta?.hardware?.[id];
                      const isUnsupported = status === "unsupported";
                      // Hardware and variant selectors must not deadlock when
                      // checkpoint families have disjoint targets (for
                      // example NVIDIA NVFP4 and AMD MXFP4). selectHardware
                      // already switches to a fitting variant, so keep this
                      // hardware clickable whenever any recipe variant runs
                      // on it.
                      const fittingVariantKey = pickFittingVariant(recipe, p, id);
                      const fittingVariant = recipe.variants?.[fittingVariantKey];
                      // Per-role PD now sizes each pool independently, so hardware
                      // only needs to fit 1× model per node (standard precision
                      // check is enough). The old co-located single-node check
                      // (2× model on one node) is no longer the default UX.
                      const disabled = isUnsupported || !fittingVariantKey;
                      const verifiedNote = status === "verified"
                        ? "\n\nVerified — author has tested this hardware end-to-end"
                        : "";
                      const currentVariantRunsHere = recipe.meta?.supported_variants?.[id]
                        ? !variantUnavailableReason(recipe, variant, id, p) && (variantChosen.current || fittingVariantKey === variant)
                        : precisionOk && variantHardwareOk;
                      const fittingVariantLabel = (fittingVariant?.label || fittingVariant?.precision || fittingVariantKey)?.toUpperCase();
                      const presetsHere = Object.values(recipe.presets || {}).filter((x) => x.hardware === id);
                      const presetNote = presetsHere.length && !disabled
                        ? `\n\nTuned presets: ${presetsHere.map((x) => x.label).join(", ")}`
                        : "";
                      const reason = isUnsupported
                          ? `Not yet supported on ${p.display_name} — this model doesn't run here today, may be enabled in a future release`
                        : !fittingVariantKey && isUncoveredHardware(recipe, p, id)
                          ? uncoveredHardwareReason(recipe, p)
                        : !fittingVariantKey
                          ? `No variant of this model currently runs on ${p.display_name}`
                        : !currentVariantRunsHere
                          ? `${p.description}\n\nSelecting ${p.display_name} also switches Variant to ${fittingVariantLabel}.${verifiedNote}`
                          : `${p.description}${verifiedNote}`;
                      return (
                        <Pill
                          key={id}
                          active={hwId === id}
                          disabled={disabled}
                          onClick={() => !disabled && selectHardware(id)}
                          title={reason + presetNote}
                        >
                          <HwStatusDot status={status} />
                          <span className="font-semibold">{p.display_name}</span>
                          {!p.unified_memory && p.vram_gb > 0 && p.gpu_count > 0 && (
                            <span className="text-muted-foreground ml-1.5 font-mono">
                              {Math.round(p.vram_gb / p.gpu_count)}G/{acceleratorUnit(p)}
                            </span>
                          )}
                          {presetsHere.length > 0 && !disabled && (
                            <span className="ml-1.5 rounded bg-vllm-blue/12 px-1 py-px text-[10px] font-medium text-vllm-blue">
                              {presetsHere.length === 1 ? "preset" : `${presetsHere.length} presets`}
                            </span>
                          )}
                        </Pill>
                      );
                    })}
                  </PillGroup>
                </div>
              ))}
              {coverage && (
                <p className="text-[11px] text-muted-foreground/80 pt-1.5">
                  This recipe covers only {brandsLabel(coverage.brands)} hardware. It has no configuration for the greyed
                  {" "}{brandsLabel(coverage.missing_brands)} hardware, so it doesn&apos;t say whether vLLM runs the model there.
                </p>
              )}
              {showTpUsageHint && !result.pcp && !result.instanceTopology && !result.deploymentError && (
                <p className="text-[11px] text-muted-foreground/80 pt-1.5">
                  {hwProfile?.generation === "cpu"
                    ? `This recipe runs on ${effectiveTp} CPU NUMA ${effectiveTp === 1 ? "node" : "nodes"} on the selected node — add`
                    : `This recipe runs on ${effectiveTp} of ${hwGpuCount} GPUs on the selected node — add`}
                  <code className="font-mono mx-1 px-1 py-0.5 rounded bg-foreground/5 text-[10px]">--tensor-parallel-size N</code>
                  via Advanced to scale up.
                </p>
              )}
              {showDepUsageHint && (
                <p className="text-[11px] text-muted-foreground/80 pt-1.5">
                  This command runs DP={depWidth} on {depWidth} of {hwGpuCount} GPUs on the selected node; give each
                  server its own GPUs to run several per node.
                </p>
              )}
            </div>
          </ConfigRow>

          {/* Variant */}
          <ConfigRow
            label="Variant"
            hint={hwProfile.unified_memory
              ? "Estimated memory to load weights. Leave shared memory for serving, the OS, and other apps."
              : "VRAM shown is the minimum to LOAD the model (weights + CUDA/vLLM runtime overhead, ≈ params × bytes × 1.2). It's not a serving budget — long context or large batch typically needs 1.5–2× more for KV cache."}
          >
            <PillGroup>
              {Object.entries(recipe.variants || {}).filter(([key]) => !hiddenVariants.has(key)).map(([key, v]) => {
                const shown = variantDisplay(recipe, key);
                // A listed hardware choice is fixed until the reader changes
                // it. Elsewhere variants can still switch to compatible hardware.
                const reason = scopedVariants && variantUnavailableReason(recipe, key, hwId, hwProfile);
                const currentHardwareOk = variantRunsOnHardware(hwProfile, v, hwId);
                const disabled = scopedVariants ? !!reason : !Object.entries(taxonomy.hardware_profiles || {}).some(
                  ([candidateId, candidateProfile]) => recipe.meta?.supported_variants
                    ? !variantUnavailableReason(recipe, key, candidateId, candidateProfile)
                    : isHardwareSupported(recipe, candidateId) && variantRunsOnHardware(candidateProfile, v, candidateId)
                );
                const fallbackHwId = currentHardwareOk || disabled
                  ? hwId
                  : pickDefaultHardware(taxonomy.hardware_profiles, v, recipe, key);
                const fallbackHw = taxonomy.hardware_profiles?.[fallbackHwId];
                return (
                  <Pill
                    key={key}
                    active={variant === key}
                    disabled={disabled}
                    onClick={() => !disabled && selectVariant(key)}
                    title={
                      disabled
                        ? reason || `No currently supported hardware can run ${shown.label?.toUpperCase()}`
                        : !currentHardwareOk
                          ? [
                              shown.description,
                              `Selecting this variant also switches Hardware to ${fallbackHw?.display_name || fallbackHwId}.`,
                              `Min ${v.vram_minimum_gb} GB to load — add KV cache for serving.${isHardwareScalable(fallbackHw) ? " Scale out via multi-node if needed." : ""}`,
                            ].filter(Boolean).join("\n\n")
                        : [
                            shown.description,
                            `Min ${v.vram_minimum_gb} GB to load — add KV cache for serving.${isHardwareScalable(hwProfile) ? " Scale out via multi-node if needed." : ""}`,
                          ].filter(Boolean).join("\n\n")
                    }
                  >
                    {/* The checkpoint's own footprint, never the per-GPU
                        `hardware_overrides.<gpu>.vram_minimum_gb` offload budget:
                        the pill describes the variant, so its number must not
                        shift when Hardware changes. The offload budget stays in
                        the fit/gating path (fitsSingleNode) and in hardware_notes. */}
                    <span className="font-mono font-semibold">{shown.label?.toUpperCase()}</span>
                    <span className="text-muted-foreground ml-1.5 font-mono">{v.vram_minimum_gb} GB</span>
                  </Pill>
                );
              })}
            </PillGroup>
            {/* Active variant's description + the checkpoint it actually serves.
                Mirrors the Strategy / KV Offload rows, which already render the
                active option's description under the pills — this row was the
                only one without it, so two things stayed invisible: the
                description (it lived only in the pill's native `title`, which
                touch and keyboard users never get), and the served repo, which
                for a variant with its own `model_id` is NOT what the header's
                "View on HuggingFace" points at. That link is deliberately the
                recipe's own HF id — it's the page identity (`findVariantRedirect`
                maps a variant repo back to this page), so the per-checkpoint link
                belongs here, next to the pick that determines it.
                Rendered for every variant, including ones that inherit
                `model.model_id`: a line that appears for some pills and vanishes
                for others is harder to learn than one that's always there. */}
            {(currentVariantDescription || variantLink) && (
              <div className="mt-2 space-y-1">
                {currentVariantDescription && (
                  <p className="text-[11px] text-muted-foreground leading-snug">
                    {currentVariantDescription}
                  </p>
                )}
                {variantLink && (
                  <a
                    href={variantLink.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 text-[11px] font-mono text-muted-foreground hover:text-vllm-blue transition-colors"
                  >
                    {variantLink.hub === "huggingface"
                      ? <HuggingFaceIcon className="w-3 h-3" />
                      : variantLink.hub === "modelscope"
                        ? <ModelScopeIcon className="w-3 h-3" />
                        : <Globe className="w-3 h-3" />}
                    {variantLink.hub !== "huggingface" && `${variantLink.provider}: `}
                    {variantLink.modelId}
                    <ExternalLink size={9} />
                  </a>
                )}
                {hub?.note && (
                  <p className="text-[11px] text-muted-foreground leading-snug">
                    {hub.note}
                  </p>
                )}
              </div>
            )}
          </ConfigRow>

          {/* Strategy — always in effect, including under Mooncake: the KV
              layer composes with (never overrides) the parallelism choice.
              Each Mooncake instance runs this strategy's command. */}
          <ConfigRow label="Strategy">
            <PillGroup>
              {compatibleStrategies.map((s) => {
                const poolOnly = s === "pd_cluster" && !isStrategySupported(s) && pdPoolChoices.length > 0;
                const choosePool = poolOnly && pdPoolChoices.length > 1;
                const supported = isStrategySupported(s) || poolOnly;
                return (
                  <Pill
                    key={s}
                    active={activeServingStrategy === s}
                    disabled={!supported}
                    controls={choosePool ? pdPoolChoiceId : undefined}
                    onClick={() => {
                      if (choosePool) document.getElementById(pdPoolChoiceId)?.focus();
                      else if (poolOnly && s !== activeServingStrategy) selectPreset(pdPoolChoices[0].key);
                      else selectStrategy(s);
                    }}
                    title={choosePool ? "Choose a qualified PD pool in the Preset row." : supported
                      ? strategies[s]?.description
                      : `${strategies[s]?.display_name || s} isn't supported on ${hwProfile.display_name || hwId} for this model.`}
                  >
                    <span className="font-semibold">{strategies[s]?.display_name || s}</span>
                    {s === recommended && supported && (
                      <Sparkles size={10} className="text-vllm-yellow ml-1" />
                    )}
                  </Pill>
                );
              })}
            </PillGroup>
            {strategies[activeServingStrategy]?.description && (
              <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                {strategies[activeServingStrategy].description.split("\n")[0]}
                {isKvStoreActive && activeServingStrategy !== "pd_cluster" && (
                  <span className="text-vllm-blue/80"> Each Mooncake instance runs this strategy.</span>
                )}
              </p>
            )}
            {strategies[activeServingStrategy]?.orientation && (() => {
              const o = strategies[activeServingStrategy].orientation;
              const { label, classes } = o === "latency"
                ? { label: "Latency oriented", classes: "bg-green-500/20 text-green-600 dark:text-green-400" }
                : o === "balanced"
                  ? { label: "Balanced", classes: "bg-blue-500/20 text-blue-600 dark:text-blue-400" }
                  : o === "production"
                    ? { label: "Production deployment", classes: "bg-purple-500/20 text-purple-700 dark:text-purple-400" }
                    : { label: "Throughput oriented", classes: "bg-amber-500/20 text-amber-700 dark:text-amber-400" };
              return (
                <span className={`inline-block text-[10px] font-medium mt-1.5 px-1.5 py-0.5 rounded ${classes}`}>
                  {label}
                </span>
              );
            })()}
          </ConfigRow>

          {/* Tuned presets — named, evidence-backed deltas for this exact GPU
              (and strategy), e.g. an InferenceX lane. Baseline is the
              recipe's generic command; the runbook lives under the guide. */}
          {hwPresets.length > 0 && (() => {
            const selected = result?.preset?.selected ?? "baseline";
            const active = hwPresets.find((p) => p.key === selected);
            const here = (p) => (!p.strategy || p.strategy === activeStrategy) && (!p.variants?.length || p.variants.includes(variant));
            const hereHasDefault = hwPresets.some((p) => p.default && here(p));
            const point = result?.preset?.point;
            const img = result?.preset?.image;
            return (
              <ConfigRow label="Preset" nested hint="Tuned configurations qualified on this hardware. Picking one for another strategy switches the strategy. Baseline is the recipe's generic command.">
                <PillGroup>
                  {hwPresets.map((p) => {
                    const elsewhere = p.strategy && p.strategy !== activeStrategy;
                    const sName = strategies[p.strategy]?.display_name || p.strategy;
                    const targetVariant = variantForPreset(p);
                    const otherVariant = targetVariant !== variant ? targetVariant : null;
                    const vName = otherVariant && (recipe.variants?.[otherVariant]?.label || recipe.variants?.[otherVariant]?.precision?.toUpperCase() || otherVariant);
                    const tags = [elsewhere && (strategies[p.strategy]?.short_label || sName), vName].filter(Boolean);
                    return (
                      <Pill key={p.key} id={p.key === (pdPoolPick || pdPoolChoices[0])?.key ? pdPoolChoiceId : undefined}
                        active={selected === p.key} pressed={selected === p.key} disabled={!targetVariant} onClick={() => selectPreset(p.key)}
                        title={!targetVariant ? "This preset cannot run on the selected hardware." :
                          [p.description || p.label, elsewhere && `Switches the strategy to ${sName}.`, vName && `Switches the variant to ${vName}.`].filter(Boolean).join("\n\n")}>
                        {p.label}
                        {tags.length > 0 && <span className="ml-1.5 text-[10px] font-normal text-muted-foreground">{tags.join(" · ")}</span>}
                      </Pill>
                    );
                  })}
                  <Pill active={selected === "baseline"} pressed={selected === "baseline"} onClick={() => selectPreset("baseline")}
                    title="The recipe's generic command for this hardware and strategy, without a tuned preset">
                    Baseline
                  </Pill>
                </PillGroup>
                <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                  {active ? (
                    <>
                      {active.workload && <span className="font-medium text-foreground/80">{active.workload}. </span>}
                      {active.description}
                      {active.source?.href && (
                        <> <a href={active.source.href} className="text-vllm-blue hover:underline" target="_blank" rel="noreferrer">{active.source.label || "Source"}</a></>
                      )}
                      {active.runbook && (
                        <> · <a href={`#preset-${active.key}`} className="text-vllm-blue hover:underline">Runbook</a></>
                      )}
                      {img && (img.vllm || img.dynamo || img.pip?.length || img.model_revision) && (
                        <span className="mt-1 block font-mono text-[10px] text-muted-foreground/80">
                          {[img.vllm && `image ${img.vllm}`, img.dynamo && `dynamo ${img.dynamo}`, ...(img.pip || []).map((x) => `pip ${x}`), img.model_revision && `model rev ${img.model_revision}`].filter(Boolean).join(" · ")}
                        </span>
                      )}
                    </>
                  ) : hereHasDefault ? (
                    "Generic command without the tuned preset's settings. Not the configuration that was qualified on this hardware."
                  ) : (
                    `No preset for ${strategies[activeStrategy]?.display_name || activeStrategy} here; the presets above switch to the strategy they were qualified on.`
                  )}
                </p>
              </ConfigRow>
            );
          })()}
          {result?.preset?.point && result.preset.point.options.length > 1 && (() => {
            // Points are usually one per benchmark concurrency; name the row after
            // it when every point declares one, else keep the generic name
            // (e.g. eval vs throughput arms).
            const byConcurrency = result.preset.point.options.every((pt) => Number.isInteger(pt.concurrency));
            return (
            <ConfigRow
              label={byConcurrency ? "Concurrency" : "Point"}
              nested
              hint={byConcurrency
                ? "Concurrency the preset was qualified at: concurrent sessions for agentic lanes, concurrent requests otherwise. Each renders its own settings."
                : "The preset's qualified operating points. Each renders its own settings."}
            >
              <PillGroup>
                {result.preset.point.options.map((pt) => (
                  <Pill key={pt.key} active={result.preset.point.selected === pt.key} pressed={result.preset.point.selected === pt.key}
                    onClick={() => selectPoint(pt.key)} title={pt.description || pt.label}>
                    {pt.label}
                  </Pill>
                ))}
              </PillGroup>
              {(() => {
                const pt = result.preset.point.options.find((x) => x.key === result.preset.point.selected);
                return pt?.description ? <p className="text-[11px] text-muted-foreground mt-2 leading-snug">{pt.description}</p> : null;
              })()}
            </ConfigRow>
            );
          })()}

          {/* PD Router — which orchestrator fronts the prefill/decode pools.
              Nested under Strategy: it only exists for pd_cluster and never
              changes the pools, just the launcher + front door. */}
          {activeServingStrategy === "pd_cluster" && (strategies.pd_cluster?.dynamo || strategies.pd_cluster?.smg || strategies.pd_cluster?.ascend) && (
            <ConfigRow label="PD Router" nested>
              <PillGroup>
                <Pill
                  active={effPdRouter === "vllm"}
                  pressed={effPdRouter === "vllm"}
                  disabled={!!layoutRouterReason("vllm")}
                  onClick={() => selectPdRouter("vllm")}
                  title={layoutRouterReason("vllm") || "Native vllm-router in PD mode — prefill/decode workers are plain `vllm serve` processes on fixed HTTP ports."}
                >
                  <span className="font-semibold">vLLM Router</span>
                </Pill>
                {strategies.pd_cluster.dynamo && <Pill
                  active={effPdRouter === "dynamo"}
                  pressed={effPdRouter === "dynamo"}
                  disabled={!!layoutRouterReason("dynamo") || !dynamoOk}
                  onClick={() => dynamoOk && selectPdRouter("dynamo")}
                  title={layoutRouterReason("dynamo") || (dynamoOk
                    ? strategies.pd_cluster.dynamo.description
                    : hub?.unsupported_routers?.dynamo || `Dynamo isn't available on ${hwProfile.display_name || hwId} — it needs ${(strategies.pd_cluster.dynamo.brands || []).join(" / ")} hardware.`)}
                >
                  <span className="font-semibold">{strategies.pd_cluster.dynamo.display_name || "Dynamo"}</span>
                </Pill>}
                {strategies.pd_cluster.smg && <Pill
                  active={effPdRouter === "smg"}
                  pressed={effPdRouter === "smg"}
                  disabled={!!layoutRouterReason("smg") || !!smgReason}
                  onClick={() => !smgReason && selectPdRouter("smg")}
                  title={layoutRouterReason("smg") || smgReason || strategies.pd_cluster.smg.description}
                >
                  <span className="font-semibold">SMG</span>
                </Pill>}
                {ascendVisible && strategies.pd_cluster.ascend && <Pill
                  active={effPdRouter === "ascend"}
                  pressed={effPdRouter === "ascend"}
                  disabled={!!ascendReason || !!layoutRouterReason("ascend")}
                  onClick={() => !ascendReason && selectPdRouter("ascend")}
                  title={layoutRouterReason("ascend") || ascendReason || strategies.pd_cluster.ascend.description}
                >
                  <span className="font-semibold">{strategies.pd_cluster.ascend.display_name || "Ascend Router"}</span>
                </Pill>}
              </PillGroup>
              <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                {effPdRouter === "dynamo"
                  ? strategies.pd_cluster.dynamo.description
                  : effPdRouter === "smg" ? (isSmgGrpc ? "SMG gRPC router with NIXL prefill/decode workers. Supports TP/TEP pools without KV offload." : strategies.pd_cluster.smg.description)
                  : effPdRouter === "ascend" ? strategies.pd_cluster.ascend.description
                  : "vllm-router with --vllm-pd-disaggregation fronts the pools; each role is a `vllm serve` on its own HTTP port."}
                {strategies.pd_cluster[effPdRouter]?.docs && (
                  <>
                    {" "}
                    <a
                      href={isSmgGrpc ? strategies.pd_cluster.smg.grpc.docs : strategies.pd_cluster[effPdRouter].docs}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-0.5 text-vllm-blue hover:underline"
                    >
                      Docs <ExternalLink size={9} />
                    </a>
                  </>
                )}
              </p>
              {result.routerUnavailableReason && (
                <p className="text-[11px] text-amber-600 mt-2">{result.routerUnavailableReason} Showing vLLM Router commands.</p>
              )}
              {result.parserWarnings?.map((warning) => (
                <p key={warning} className="text-[11px] text-amber-600 mt-2">{warning}</p>
              ))}
            </ConfigRow>
          )}

          {effPdRouter === "smg" && recipe.model?.smg_grpc && (
            <ConfigRow label="SMG transport" nested>
              <PillGroup>
                {["http", "grpc"].map((transport) => (
                  <Pill key={transport} active={pdTransport === transport} pressed={pdTransport === transport}
                    onClick={() => {
                      setPdTransport(transport);
                      syncUrl({ pd_transport: transport === "http" ? "" : transport });
                    }}>
                    {transport === "grpc" ? "gRPC" : "HTTP"}
                  </Pill>
                ))}
              </PillGroup>
              <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                {isSmgGrpc
                  ? "SMG handles tokenization, tools and reasoning. Text Only is optional. Docker workers install the gRPC servicer at startup. Clients still use the HTTP API on SMG."
                  : "HTTP workers handle tokenization, tools and reasoning."}
              </p>
            </ConfigRow>
          )}

          {/* PD Connector — the connector that moves KV from the prefill to the
              decode pool. Nested under Strategy beside PD Router: it changes
              each role's --kv-transfer-config and the router's KV mode, never
              the pools. A connector this hardware or router can't run is
              disabled with the reason. */}
          {activeServingStrategy === "pd_cluster" && Object.keys(pdConnectors).length > 1 && (
            <ConfigRow label="PD Connector" nested hint="Connector that moves each request's KV cache from the prefill pool to the decode pool. KV Offload tiers below compose with it.">
              <PillGroup>
                {Object.entries(pdConnectors).filter(([key]) => key !== "mooncake_ascend" || ascendVisible).map(([key, c]) => {
                  const reason = pdConnectorReason(key);
                  return (
                    <Pill key={key} active={effPdConnector === key} pressed={effPdConnector === key} disabled={!!reason}
                      onClick={() => !reason && selectPdConnector(key)} title={reason || c.description}>
                      <span className="font-semibold">{c.display_name || key}</span>
                    </Pill>
                  );
                })}
              </PillGroup>
              <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                {pdConnectors[effPdConnector]?.description}
                {pdConnectors[effPdConnector]?.docs && (
                  <>
                    {" "}
                    <a href={pdConnectors[effPdConnector].docs} target="_blank" rel="noopener noreferrer"
                      className="inline-flex items-center gap-0.5 text-vllm-blue hover:underline">
                      Docs <ExternalLink size={9} />
                    </a>
                  </>
                )}
              </p>
              {result.kvConnector?.unavailableReason && (
                <p className="text-[11px] text-amber-600 mt-2">
                  {result.kvConnector.unavailableReason} Showing {pdConnectors[effPdConnector]?.display_name || effPdConnector} commands.
                </p>
              )}
            </ConfigRow>
          )}

          {/* KV Offload — every option COMPOSES with the serving strategy
              above (the KV layer is orthogonal to parallelism). Simple/LMCache
              append a connector to the current command; Mooncake additionally
              wraps it in a router-fronted instance deployment (kv_store_lb).
              Both Mooncake topologies share one pill here; the Store Topology
              row below picks between them. */}
          <ConfigRow label="KV Offload">
            <PillGroup>
              <Pill
                active={activeKvOffload === ""}
                onClick={() => selectKvOffload("")}
                title="No KV offload — vLLM keeps the KV cache in GPU memory."
              >
                <span className="font-semibold">Off</span>
              </Pill>
              {(() => {
                // Gating helpers are shared with synthesis. Grouped options
                // collapse into one pill at the group's `order`; the row
                // reads Off · Simple · Offloading · Mooncake · LMCache.
                const pills = Object.entries(kvOffloadOptions)
                  .filter(([, opt]) => !opt.group)
                  .map(([key, opt]) => {
                    const allowed = kvOptAllowed(key);
                    return {
                      order: opt.order ?? 99,
                      el: (
                        <Pill
                          key={key}
                          active={activeKvOffload === key}
                          disabled={!allowed}
                          onClick={() => allowed && selectKvOffload(key)}
                          title={allowed ? opt.description : kvDisabledReason(key)}
                        >
                          <span className="font-semibold">{opt.label || opt.display_name || key}</span>
                        </Pill>
                      ),
                    };
                  });
                // One pill per group; disabled only when no member is
                // selectable, borrowing the leading member's reason.
                for (const [gKey, members] of Object.entries(kvGroupMembers)) {
                  const group = kvOffloadGroups[gKey] || {};
                  const selectable = members.filter(kvOptAllowed);
                  const isActive = activeKvGroup === gKey;
                  pills.push({
                    order: group.order ?? 99,
                    el: (
                      <Pill
                        key={`__group_${gKey}`}
                        active={isActive}
                        disabled={selectable.length === 0}
                        onClick={() => selectable.length > 0 && !isActive && selectKvOffload(selectable[0])}
                        title={selectable.length > 0
                          ? (group.tooltip || group.description)
                          : kvDisabledReason(members[0])}
                      >
                        <span className="font-semibold">{group.label || group.display_name || gKey}</span>
                      </Pill>
                    ),
                  });
                }
                if (compatibleKvStoreStrategies.length > 0) {
                  // One merged pill for the framework; the Store Topology row
                  // below picks centralized vs distributed. Disabled only when
                  // NO topology can run here. First click lands on the leading
                  // topology in display order (distributed — embedded, no
                  // extra store process).
                  const supported = compatibleKvStoreStrategies.filter((s) => isKvStoreSupported(s));
                  const brandOk = isKvStoreBrandSupported(hwProfile);
                  const selectable = !isXpuHardware && hwScalable && brandOk
                    && kvOffloadAllowedByStrategy && supported.length > 0;
                  const defaultId = supported[0];
                  const disabledTitle = pcpDeployment ? pcpDeployment.offloadReason : isXpuHardware
                    ? "Mooncake isn't validated on Intel XPU — serve directly with the Docker image."
                    : !kvOffloadAllowedByStrategy
                    ? `${strategies[activeServingStrategy]?.display_name || activeServingStrategy} already fronts its ranks with its own router, which a Mooncake deployment would replace. Pick another strategy to layer Mooncake on.`
                    : !brandOk
                    ? `Mooncake's transfer engine ships CUDA and ROCm builds only — not available on ${hwProfile.brand || ""} ${hwProfile.display_name || hwId} backends.`
                    : !hwScalable
                      ? `${hwProfile.display_name || "This hardware"} is a single-GPU workstation and can't run a multi-node KV-store deployment.`
                      : `Mooncake KV store is not supported on ${hwProfile.display_name || hwId}.`;
                  pills.push({
                    order: MOONCAKE_PILL_ORDER,
                    el: (
                      <Pill
                        key="__mooncake"
                        active={isKvStoreActive}
                        disabled={!selectable}
                        onClick={() => selectable && !isKvStoreActive && selectKvOffload(defaultId)}
                        title={selectable
                          // One-liner for the tooltip — the full framework
                          // background renders under the row once active.
                          ? "Mooncake — distributed KV cache: vLLM instances share prefix KV through a coordinated CPU-DRAM pool. Composes with the selected strategy — each instance runs it."
                          : disabledTitle}
                      >
                        <span className="font-semibold">Mooncake Store</span>
                      </Pill>
                    ),
                  });
                }
                return pills.sort((a, b) => a.order - b.order).map((p) => p.el);
              })()}
              {kvConnectorFeatures.length > 0 && (
                <span className="w-px self-stretch bg-border mx-1.5" aria-hidden />
              )}
              {kvConnectorFeatures.map(([key, f]) => {
                const { allowed, title } = featureToggleState(key, f);
                const on = features.includes(key) && allowed;
                return (
                  <Pill
                    key={key}
                    active={on}
                    pressed={on}
                    disabled={!allowed}
                    onClick={() => allowed && toggleFeature(key)}
                    title={title}
                  >
                    {on
                      ? <Check size={12} className="inline-block mr-1 -mt-0.5" />
                      : <span className="mr-1 text-muted-foreground" aria-hidden>+</span>}
                    <span className="font-semibold">{f.label || key}</span>
                  </Pill>
                );
              })}
            </PillGroup>
            {/* Active option's description below the pills — same pattern as
                the Strategy row's text. Composing options read the taxonomy
                (description + docs_url); Mooncake shows framework-level
                background here, while the topology-specific text lives under
                the Store Topology row. */}
            {(() => {
              // Grouped options show the group background here; member text
              // renders under the sub-row.
              const opt = (activeKvGroup && kvOffloadGroups[activeKvGroup])
                || kvOffloadOptions[activeKvOffload];
              const text = pcpDeployment ? pcpDeployment.offloadReason
                : opt?.description || (isKvStoreActive ? MOONCAKE_BACKGROUND : null);
              const docs = poolLayout?.setup_url || opt?.docs_url || (isKvStoreActive ? MOONCAKE_DOCS_URL : null);
              const pdRoles = activeServingStrategy === "pd_cluster" ? kvOffloadOptions[activeKvOffload]?.pd?.roles : null;
              const connectorNotes = kvConnectorFeatures
                .filter(([key, f]) => features.includes(key) && featureToggleState(key, f).allowed)
                .map(([key, f]) => (
                  <p key={key} className="text-[11px] text-muted-foreground mt-2 leading-snug">
                    <span className="font-medium text-foreground/80">{f.label || key}:</span> {f.description}
                  </p>
                ));
              return text || connectorNotes.length ? (
                <>
                {text && <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                  {text}
                  {pdRoles && ` Under Prefill/Decode it joins the ${pdRoles.join(" and ")} role's KV transfer connector in a MultiConnector.`}
                  {docs && (
                    <>
                      {" "}
                      <a href={docs} target="_blank" rel="noreferrer" className="underline underline-offset-2 hover:text-foreground">
                        {activePoolPreset ? "Pool setup guide" : "Docs"} ↗
                      </a>
                    </>
                  )}
                </p>}
                {connectorNotes}
                </>
              ) : null;
            })()}
          </ConfigRow>


          {/* Members of the active merged pill — same idiom as Store
              Topology below; kv_offload points at a concrete member id. */}
          {activeKvGroup && (kvGroupMembers[activeKvGroup] || []).length > 1 && (
            <ConfigRow label={kvOffloadGroups[activeKvGroup]?.sub_row_label || "Options"} nested>
              <PillGroup>
                {kvGroupMembers[activeKvGroup].map((key) => {
                  const opt = kvOffloadOptions[key];
                  const allowed = kvOptAllowed(key);
                  return (
                    <Pill
                      key={key}
                      active={activeKvOffload === key}
                      disabled={!allowed}
                      onClick={() => allowed && selectKvOffload(key)}
                      title={allowed ? opt.description : kvDisabledReason(key)}
                    >
                      {opt.label || opt.display_name || key}
                    </Pill>
                  );
                })}
              </PillGroup>
              {kvOffloadOptions[activeKvOffload]?.description && (
                <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                  {kvOffloadOptions[activeKvOffload].description}
                </p>
              )}
            </ConfigRow>
          )}

          {/* Store topology — Mooncake only. Same one-of-N idiom as the
              spec_decoding method row; both YAMLs stay separate deployment
              specs, this row just picks which id kv_offload points at. */}
          {isKvStoreActive && compatibleKvStoreStrategies.length > 1 && (
            <ConfigRow label="Store Topology" nested>
              <PillGroup>
                {compatibleKvStoreStrategies.map((s) => {
                  const supported = isKvStoreSupported(s);
                  return (
                    <Pill
                      key={s}
                      active={activeKvOffload === s}
                      disabled={!supported}
                      onClick={() => supported && selectKvOffload(s)}
                      title={supported
                        ? strategies[s]?.description
                        : `${strategies[s]?.display_name || s} is not supported on ${hwProfile.display_name || hwId}.`}
                    >
                      {strategies[s]?.label || strategies[s]?.display_name || s}
                    </Pill>
                  );
                })}
              </PillGroup>
              {/* Active topology's description — embedded vs standalone-store
                  specifics belong to this row, not the KV Offload row. */}
              {strategies[activeKvOffload]?.description && (
                <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
                  {strategies[activeKvOffload].description.split("\n")[0]}
                </p>
              )}
            </ConfigRow>
          )}

          {/* Instances — Mooncake only: independent vLLM engines behind the
              router. Orthogonal to Nodes, which keeps meaning "nodes per
              instance" (an instance can itself span nodes like multi_node_tp).
              Hidden when Mooncake composes into PD — the PD pools size
              themselves. */}
          {kvInstancesActive && (
            <ConfigRow
              label="Instances"
              nested
              hint="Independent vLLM engines sharing the Mooncake KV pool; a cache-aware router fronts them at 2+ instances. Each instance spans the node count picked in the Nodes row below."
            >
              <div className="inline-flex flex-wrap items-center gap-2 text-sm">
                <input
                  type="number"
                  min={1}
                  max={16}
                  aria-label="Number of vLLM instances"
                  value={result.instances || kvInstances || 1}
                  onChange={(e) => selectKvInstances(e.target.value)}
                  className="w-14 px-2 py-1 text-sm font-mono tabular-nums rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-vllm-blue/40"
                />
                <span className="text-xs text-muted-foreground tabular-nums">
                  × {nodeCount} node{nodeCount > 1 ? "s" : ""} × {hwProfile.gpu_count || 8} GPUs
                  = {(result.instances || 1) * nodeCount * (hwProfile.gpu_count || 8)} GPUs total
                </span>
              </div>
            </ConfigRow>
          )}

          {/* Nodes — two number inputs for PD (one per pool), pills otherwise */}
          {activeStrategy === "pd_cluster" ? (
            <ConfigRow
              label={pdHasInstances ? "Nodes / Instance" : "Nodes"}
              hint={result.pdLaunch ? "The selected preset defines the hosts and devices for each role."
                : sharedNode ? "This preset runs both pools on one host. Prefill uses the first half of its devices and Decode uses the second half."
                : pdHasInstances ? "Each instance uses the selected number of dedicated nodes. The total includes every prefill and decode instance."
                : pdModes.length > 1
                ? "Each pool (prefill / decode) sizes and shards independently — pick its parallelism (TP / TEP / DEP) and node count. Total cluster = prefill_nodes + decode_nodes."
                : "Each pool (prefill / decode) sizes independently. Total cluster = prefill_nodes + decode_nodes."}
            >
              <div className="flex flex-col gap-2 text-sm">
                <PdNodeInput
                  label="Prefill"
                  instances={result.prefill?.instanceCount}
                  value={effPdPrefillNodes}
                  sharedNode={sharedNode || pooledSharedNode}
                  fixedRole={result.pdLaunch && result.prefill}
                  devices={result.prefill?.devices ?? prefillDevices}
                  gpuPerNode={prefillPerNode}
                  onChange={(n, stepping) => setPdNodes("prefill", n, stepping)}
                  modes={prefillModes}
                  parallelism={effPdPrefillPar}
                  onParChange={(m) => setPdPar("prefill", m)}
                />
                <PdNodeInput
                  label="Decode"
                  instances={result.decode?.instanceCount}
                  value={effPdDecodeNodes}
                  sharedNode={sharedNode || pooledSharedNode}
                  fixedRole={result.pdLaunch && result.decode}
                  devices={result.decode?.devices ?? decodeDevices}
                  gpuPerNode={decodePerNode}
                  onChange={(n, stepping) => setPdNodes("decode", n, stepping)}
                  modes={selection.modes ?? pdAvailableModes.decode}
                  showSingleMode={selection.modes?.length === 1 && pdAvailableModes.decode.length > 1}
                  parallelism={effPdDecodePar}
                  onParChange={(m) => setPdPar("decode", m)}
                />
                {selection.pools && Object.entries(restoreReasons ?? {}).map(([role, reason]) => (
                  <p key={role} className="text-xs text-muted-foreground">
                    {reason} Using the configured {selection.pools[role].nodes} nodes.
                  </p>
                ))}
                {hasDcp && (
                  <div className="flex items-center gap-2" title="--decode-context-parallel-size">
                    <span className="w-12 shrink-0 text-xs font-medium text-muted-foreground">DCP</span>
                    {dcpPills}
                  </div>
                )}
                <span className="text-xs text-muted-foreground tabular-nums">
                  {pooledSharedNode ? "1 shared node" : sharedNode ? <>1 shared node · <code>{effectiveEndpoints.PD_WORKER_HOST || "$PD_WORKER_HOST"}</code></> : result.pdLaunch ? <>
                    total {result.prefill.poolGpus + result.decode.poolGpus} NPUs · {result.nodeCount} nodes
                  </> : <>
                    total {prefillTotalNodes * prefillPerNode + decodeTotalNodes * decodePerNode} {dockerMeta.isNpu ? "NPUs" : "GPUs"}
                    · {pdTotalNodes} node{pdTotalNodes === 1 ? "" : "s"}
                  </>}
                </span>
              </div>
            </ConfigRow>
          ) : (
            // Under Mooncake the row means "nodes per instance" — the label
            // and tooltips say so, and totals multiply by the instance count
            // (the plain "2 × GPUs" math would understate the deployment).
            <ConfigRow
              label={kvInstancesActive ? "Nodes / Instance" : "Nodes"}
              hint={kvInstancesActive
                ? "Node count of EACH vLLM instance — an instance shards across nodes via the selected strategy's multi-node layout. Total nodes = Instances × this."
                : undefined}
            >
              <PillGroup>
                {shownNodeOptions.map(({ n, disabled }) => {
                  // Multi-node pill is disabled when the recipe declares no
                  // multi_node_* (or pd_cluster) strategy (small dense models
                  // commonly omit these), or when the active hardware can't be
                  // clustered (single-GPU workstation, e.g. DGX Station).
                  const noMultiNode = n > 1 && (!supportsMultiNode || !hwScalable || isXpuHardware);
                  const noMultiNodeStrategy = n > 1 && !noMultiNode &&
                    multiNodeUnavailable(recipe, strategies, hwProfile, currentVariant, hwId);
                  // Single-node pill is disabled when the variant can't fit on
                  // one node of the selected hardware — same struck-through
                  // treatment as unsupported hardware pills. Multi-node still
                  // works because weights shard across nodes.
                  const singleNodeDoesntFit =
                    n === 1 && !fitsSingleNode(hwProfile, currentVariant, hwId);
                  // Also disabled when no single-node strategy is offered here
                  // (e.g. an 8-GPU strategy_min_gpus floor on a 4-GPU tray) —
                  // otherwise Single-node leaves only pd_cluster in the Strategy row.
                  const singleNodeNoStrategy =
                    n === 1 && !singleNodeDoesntFit &&
                    needsMultiNode(recipe, strategies, hwProfile, currentVariant, hwId);
                  // TPU pods name their slice topology (v7x scales the third
                  // axis: 4 hosts -> 2x2x4), shown in place of the count suffix.
                  const topo = n > 1 && hwProfile?.slice_topology
                    ? hwProfile.slice_topology.replace("{n}", String(n))
                    : null;
                  return (
                    <Pill
                      key={n}
                      active={nodeCount === n}
                      disabled={disabled}
                      onClick={() => !disabled && selectNodes(n)}
                      title={
                        noMultiNode
                          ? isXpuHardware
                            ? "Multi-node clustering isn't validated on Intel XPU — serve single-node with the Docker image."
                            : !hwScalable
                            ? `${hwProfile.display_name || "This hardware"} is a single-GPU workstation and can't be clustered into multiple nodes.`
                            : "This recipe does not declare a multi-node strategy. Fits in a single node."
                          : noMultiNodeStrategy
                            ? `This recipe runs single-node on ${hwProfile.display_name || "this hardware"} — no multi-node strategy here. Disaggregated PD sizes its own pools.`
                          : singleNodeDoesntFit
                            ? `Single-node can't fit this variant on ${hwProfile.display_name || "the selected hardware"} (${variantVramMinimumGb(currentVariant, hwId)}GB > ${hwProfile.vram_gb}GB) — use multi-node`
                            : singleNodeNoStrategy
                            ? `This recipe needs more GPUs than one ${hwProfile.display_name || "node"} has (${hwProfile.gpu_count || 8}) — use multi-node`
                            : n === 1
                              ? kvInstancesActive
                                ? `Each vLLM instance runs on a single node${(result.instances || 1) > 1 ? ` — ${result.instances} instances = ${result.instances} nodes total (plus master${result.store ? "/store" : ""})` : ""}.`
                                : "Single-node deployment."
                              : kvInstancesActive
                                ? `Each instance spans ${n} nodes × ${hwProfile.gpu_count || 8} GPUs${(result.instances || 1) > 1 ? ` — ${result.instances} instances = ${(result.instances || 1) * n * (hwProfile.gpu_count || 8)} GPUs total` : ` = ${n * (hwProfile.gpu_count || 8)} GPUs`}.`
                                : `${n} nodes × ${hwProfile.gpu_count || 8} GPUs = ${n * (hwProfile.gpu_count || 8)} GPUs total. Scale further by replicating the worker command with higher --node-rank / --data-parallel-start-rank.`
                      }
                    >
                      <span className="font-semibold">{n === 1 ? "Single-node" : topo ? `Multi-node (${n}): ${topo} TPU` : `Multi-node (example: ${n})`}</span>
                      {n > 1 && !disabled && !topo && (
                        <span className="text-muted-foreground ml-1.5 font-mono">
                          {n * (hwProfile.gpu_count || 8)}×{acceleratorUnit(hwProfile)}
                        </span>
                      )}
                    </Pill>
                  );
                })}
              </PillGroup>
            </ConfigRow>
          )}

          <ConfigRow label="Frontend">
            <PillGroup>
              {Object.entries(taxonomy.frontends || {}).map(([id, fe]) => {
                const supported = isFrontendSupported(recipe, id, frontendVariant);
                const required = result.frontendRequired || (isSmgGrpc ? "python" : null);
                const active = required ? id === required : effectiveFrontend === id;
                const disabled = !supported || (!!required && id !== required);
                return (
                  <Pill
                    key={id}
                    active={active}
                    pressed={active}
                    disabled={disabled}
                    title={!supported
                      ? `The ${fe.label} frontend is unavailable for this configuration`
                      : disabled ? "This PD router uses the Python frontend." : undefined}
                    onClick={() => selectFrontend(id)}
                  >
                    {id === "rust" && <Zap size={11} className="inline-block mr-1 -mt-0.5" fill="currentColor" aria-hidden="true" />}
                    <span className="font-semibold">{fe.label}</span>
                  </Pill>
                );
              })}
            </PillGroup>
            <p className="text-[11px] text-muted-foreground mt-2 leading-snug">
              {result.frontendRequired ? (
                "The selected PD router uses native Python vLLM workers."
              ) : isSmgGrpc ? (
                "The SMG-compatible gRPC servicer runs through vllm serve --grpc."
              ) : effectiveFrontend === "rust" ? (
                <>
                  Forces the Rust frontend, which can improve throughput and latency, especially under high concurrency.
                  {" "}vLLM refuses to start if the configuration needs a feature only the Python frontend has.
                </>
              ) : effectiveFrontend === "python" ? (
                isFrontendSupported(recipe, "rust", frontendVariant)
                  ? "Forces the Python frontend."
                  : "The Rust frontend is unavailable for this configuration, so commands force the Python frontend."
              ) : (
                "vLLM uses the Rust frontend when it supports this configuration and the Python frontend otherwise. Needs vLLM 0.37 or later; earlier releases use the Python frontend."
              )}
            </p>
          </ConfigRow>

          {/* Decode Context Parallelism — sizes come from the recipe's qualified
              list, narrowed to those dividing the TP of every role, so one pick
              keeps all node tabs consistent. Hidden when nothing is offered.
              Under PD it renders inside the Nodes row instead (dcpPills). */}
          {hasDcp && activeStrategy !== "pd_cluster" && (
            <ConfigRow label="Decode context parallel" hint="--decode-context-parallel-size">
              {dcpPills}
            </ConfigRow>
          )}

          {/* Features */}
          {generalFeatures.length > 0 && (
            <ConfigRow label="Features">
              <PillGroup>
                {generalFeatures.map(([key, f]) => {
                  // A gated pill renders struck through and keeps its toggle
                  // state, so returning to an allowed strategy or GPU restores it.
                  const { allowed, title } = featureToggleState(key, f);
                  return (
                  <Pill
                    key={key}
                    active={features.includes(key) && allowed}
                    disabled={!allowed}
                    onClick={() => allowed && toggleFeature(key)}
                    title={title}
                  >
                    {key === "spec_decoding" && (
                      <Zap size={11} className="inline-block mr-1 -mt-0.5 text-vllm-yellow" fill="currentColor" />
                    )}
                    {key === "tool_calling" && (
                      <Wrench size={11} className="inline-block mr-1 -mt-0.5 text-muted-foreground" />
                    )}
                    {key === "reasoning" && (
                      <Brain size={11} className="inline-block mr-1 -mt-0.5 text-muted-foreground" />
                    )}
                    {f?.label || key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).replace(/\bKv\b/g, "KV")}
                    {key === "spec_decoding" && (
                      <span className="ml-1.5 text-[11px] text-vllm-yellow font-normal">
                        (for low latency & small batch size)
                      </span>
                    )}
                  </Pill>
                  );
                })}
              </PillGroup>
              {/* Guidance for the active sub-mode (FEATURE_MODE_NOTES) — tuning
                  advice that outlives a tooltip, e.g. which draft_sample_method
                  suits which temperature. It hangs off the Features row rather
                  than the Spec method row below because that row only renders
                  with ≥2 modes available for the current variant: a recipe whose
                  methods are each pinned to different checkpoints (MTP on the
                  preview, DSpark on the fused release) never shows it, and the
                  note would have nowhere to live. */}
              {featuredModeKeys.map((key) => {
                const notes = FEATURE_MODE_NOTES[key];
                if (!notes || !activeFeatures.includes(key)) return null;
                const feat = recipe.features[key];
                if (!isFeatureAllowedForStrategy(feat, activeStrategy)) return null;
                const activeMode = resolveModeKey(feat, key, currentVariant, variant, hwProfile, hwId, featureModes[key]);
                const note = notes[activeMode];
                if (!note) return null;
                return (
                  <p key={`${key}-note`} className="text-[11px] text-muted-foreground mt-2 leading-snug">
                    {note}
                  </p>
                );
              })}
            </ConfigRow>
          )}

          {/* Sub-mode selector for single-select features (spec_decoding →
              MTP / DFlash / DSpark). Only shown while the parent feature is on. */}
          {featuredModeKeys.map((key) => {
            if (!activeFeatures.includes(key)) return null;
            const feat = recipe.features[key];
            // Only modes available on the current checkpoint (variant). If a
            // single method is available (e.g. FP8/NVFP4 → MTP only), the row is
            // redundant with the feature toggle, so don't render it — the toggle
            // alone means "MTP on". The DSpark checkpoint exposes {MTP, DSpark}.
            const availEntries = Object.entries(feat.modes).filter(([, m]) => isModeAllowedForVariant(m, variant));
            if (availEntries.length < 2) return null;
            const active = resolveModeKey(feat, key, currentVariant, variant, hwProfile, hwId, featureModes[key]);
            const rowLabel = key === "spec_decoding"
              ? "Spec method"
              : `${feat.label || key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).replace(/\bKv\b/g, "KV")} method`;
            return (
              <ConfigRow key={`${key}-modes`} label={rowLabel} nested>
                <PillGroup>
                  {availEntries.map(([mk, m]) => {
                    const supported = isModeSupported(m, hwProfile, hwId);
                    return (
                      <Pill
                        key={mk}
                        active={active === mk && supported}
                        disabled={!supported}
                        onClick={() => supported && selectFeatureMode(key, mk)}
                        title={!supported ? "Not supported on this hardware" : m.description}
                      >
                        {m.label || mk.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                      </Pill>
                    );
                  })}
                </PillGroup>
              </ConfigRow>
            );
          })}

          {/* Advanced (collapsed by default) */}
          <details className="group" onToggle={(e) => { if (e.currentTarget.open) track("open_advanced", { hw: hwId }); }}>
            <summary className="px-4 py-3 cursor-pointer text-[10px] font-semibold text-muted-foreground uppercase tracking-widest hover:bg-muted/30 transition-colors flex items-center gap-2 select-none list-none">
              <span>Advanced</span>
              <span className="text-muted-foreground/50 normal-case tracking-normal font-normal">
                {advanced.length > 0 ? `(${advanced.length} enabled)` : "— performance tuning"}
              </span>
              <ChevronDown size={12} className="ml-auto group-open:rotate-180 transition-transform" />
            </summary>
            <div className="px-4 pb-4 pt-1 border-t border-border/60">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {advancedOptions.filter((opt) => !opt.gatedBy || opt.gatedBy(recipe, activeStrategy)).map((opt) => (
                  <label
                    key={opt.id}
                    className={`flex items-start gap-2.5 p-2 rounded-lg border cursor-pointer transition-colors ${advanced.includes(opt.id)
                        ? "border-vllm-blue/40 bg-vllm-blue/5"
                        : "border-border hover:bg-muted/30"
                      }`}
                  >
                    <input
                      type="checkbox"
                      checked={advanced.includes(opt.id)}
                      onChange={() => toggleAdvanced(opt.id)}
                      className="accent-vllm-blue mt-0.5"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium">{opt.label}</div>
                      <div className="text-[10px] text-muted-foreground mt-0.5 leading-snug">{opt.description}</div>
                    </div>
                  </label>
                ))}
              </div>
            </div>
          </details>
        </div>
      </div>
    </TooltipProvider>
  );
}

// ── Sub-components ──

function EndpointInput({ label, hint, name, value, defaultValue, onChange }) {
  return (
    <label className="flex items-center gap-2 min-w-0">
      <span className="text-[11px] font-mono text-muted-foreground shrink-0 w-32 truncate" title={label}>
        {label}
      </span>
      <input
        type="text"
        name={name}
        value={value}
        defaultValue={defaultValue}
        placeholder={hint || ""}
        onChange={onChange && ((e) => onChange(e.target.value))}
        spellCheck={false}
        className="flex-1 min-w-0 px-2 py-1 text-xs font-mono rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-vllm-blue/40"
      />
    </label>
  );
}

// Sensible per-placeholder placeholder hints (shown when the field is empty).
function endpointHintFor(name) {
  if (name.endsWith("_DP_RPC_PORT")) return "12345";
  if (name.endsWith("_PORT")) return "port";
  if (name === "PD_WORKER_HOST" || /^(?:PREFILL|DECODE)_NODE_\d+$/.test(name)) return "host";
  if (/^VLLM_INSTANCE_\d+$/.test(name)) return "10.0.0.x";
  if (name === "MOONCAKE_MASTER_IP") return "10.0.0.1";
  if (name.endsWith("_IP")) return "10.0.0.1";
  if (name === "IFACE_NAME") return "bond0";
  if (name === "ROUTER_HOST") return "localhost";
  if (name === "MOONCAKE_CONFIG_PATH") return "/etc/mooncake/mooncake_vllm_config.json";
  if (name === "MOONCAKE_STORE_CONFIG_PATH") return "/etc/mooncake/mooncake_store_config.json";
  if (name.endsWith("DEVICE_NAME")) return "mlx5_0,mlx5_1,… (blank = auto)";
  return "value";
}

const PD_PAR_LABELS = { tp: "TP", tep: "TEP", dep: "DEP" };
const PD_PAR_TIPS = {
  tp: "Tensor parallel — one engine sharded across the pool's GPUs; only the head node serves HTTP.",
  tep: "Tensor + expert parallel — TP layout plus --enable-expert-parallel (MoE models).",
  dep: "Data + expert parallel — one vllm serve per node, DP across nodes with EP (MoE throughput).",
};

function deviceRange(devices) {
  if (devices.length === 1) return `ID ${devices[0]}`;
  return devices.every((id, i) => id === devices[0] + i)
    ? `IDs ${devices[0]}–${devices.at(-1)}`
    : `IDs ${devices.join(", ")}`;
}

function PdNodeInput({ label, value, sharedNode, devices, gpuPerNode, instances, onChange, modes, parallelism, onParChange, showSingleMode, fixedRole }) {
  const hostDevices = fixedRole?.node_commands.map((node) =>
    node.processes.flatMap((worker) => worker.devices).sort((a, b) => a - b));
  const firstDevices = hostDevices?.[0];
  const uniform = !hostDevices || hostDevices.every((ids) => ids.length === firstDevices.length && ids.every((id, i) => id === firstDevices[i]));
  const shownDevices = fixedRole ? (uniform ? firstDevices : null) : devices;
  const nodeCount = fixedRole?.nodes ?? value;
  const perNode = firstDevices?.length ?? gpuPerNode;
  const mode = fixedRole?.parallelism ?? parallelism;
  const choices = fixedRole && !modes?.includes(mode) ? [...(modes || []), mode] : modes;
  const fixedModeTip = fixedRole && `The preset uses ${PD_PAR_LABELS[mode]} for ${label}.`;
  const showPills = Array.isArray(choices) && (choices.length > 1 || showSingleMode) && typeof onParChange === "function";
  return (
    <div className="inline-flex flex-wrap items-center gap-2">
      <span className="text-xs font-medium text-muted-foreground w-12 shrink-0">{label}</span>
      {showPills && (
        <span className="inline-flex gap-1">
          {choices.map((m) => (
            <InfoTip key={m} content={fixedModeTip || PD_PAR_TIPS[m]}>
              <button
                disabled={!!fixedRole}
                onClick={() => onParChange(m)}
                aria-label={fixedRole ? PD_PAR_LABELS[m] : PD_PAR_TIPS[m]}
                aria-pressed={mode === m}
                className={`inline-flex items-center rounded-md border px-1.5 py-0.5 text-[11px] font-mono transition-all ${
                  mode === m
                    ? "border-vllm-blue bg-vllm-blue/5 text-foreground ring-1 ring-vllm-blue/20"
                    : "border-border text-muted-foreground enabled:hover:text-foreground enabled:hover:border-muted-foreground/40 enabled:hover:bg-muted/30 disabled:opacity-50"
                }`}
              >
                {PD_PAR_LABELS[m] || m.toUpperCase()}
              </button>
            </InfoTip>
          ))}
        </span>
      )}
      {sharedNode ? (
        shownDevices && <span className="text-xs text-muted-foreground tabular-nums">
          {deviceRange(shownDevices)} · {shownDevices.length} {shownDevices.length === 1 ? "device" : "devices"}
        </span>
      ) : (
        <>
          <input
            type="number"
            min={1}
            max={MAX_NODES}
            aria-label={`${label} node count`}
            value={nodeCount}
            disabled={!!fixedRole}
            onChange={(e) => {
              // The native spinner changes the number by one. Text edits carry an inputType.
              const spin = !e.nativeEvent.inputType && Math.abs(e.target.valueAsNumber - value) === 1;
              onChange(e.target.value, spin);
            }}
            onKeyDown={(e) => {
              if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
              e.preventDefault();
              onChange(value + (e.key === "ArrowUp" ? 1 : -1), true);
            }}
            className="w-14 px-2 py-1 text-sm font-mono tabular-nums rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-vllm-blue/40"
          />
          <span className="text-xs text-muted-foreground tabular-nums">
            {uniform ? (
              <>× {perNode}{instances ? ` × ${instances} instance${instances === 1 ? "" : "s"}` : ""} = {nodeCount * perNode * (instances ?? 1)}</>
            ) : `${fixedRole.poolGpus} NPUs`}{shownDevices && ` · ${deviceRange(shownDevices)} per node`}
          </span>
        </>
      )}
    </div>
  );
}

// A pick re-renders the command block above the rows; keep the clicked row
// where it was on screen (see hold-in-place.js). Buttons only, so links inside
// a row (Runbook, Source) still navigate. A button directing focus to a
// different control also lets the browser scroll its target into view.
function keepClickedRowInPlace(e) {
  const button = e.target.closest?.("button");
  if (!button || button.hasAttribute("aria-controls")) return;
  holdInPlace(e.target.closest("[data-config-row]"));
}

function ConfigRow({ label, hint, nested, children }) {
  // `nested` marks a row that only exists as a child of the pick above it
  // (Store Topology / Instances under Mooncake, the spec-method row under
  // Features): a blue left rail + slight tint expresses the ownership that
  // the flat divide-y list otherwise hides.
  return (
    <div data-config-row className={`px-4 py-3 flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-4 ${nested ? "border-l-2 border-vllm-blue/30 bg-muted/20" : ""}`}>
      <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 sm:pt-1.5 shrink-0 inline-flex items-center gap-1">
        {label}
        {hint && (
          <InfoTip content={hint}>
            <span
              className="cursor-help text-muted-foreground/60 hover:text-muted-foreground transition-colors"
              aria-label={hint}
            >
              <Info size={11} />
            </span>
          </InfoTip>
        )}
      </div>
      <div className="flex-1 min-w-0">{children}</div>
    </div>
  );
}

function PillGroup({ children }) {
  return <div className="flex flex-wrap gap-1.5">{children}</div>;
}

function HwStatusDot({ status }) {
  // Only `verified` is a meaningful signal. Everything else (including
  // undeclared GPUs) renders nothing — the pill looks clean.
  if (status !== "verified") return null;
  return <span className="inline-block w-1.5 h-1.5 rounded-full mr-1.5 shrink-0 bg-green-500" aria-hidden />;
}

function Pill({ active, onClick, title, dimmed, disabled, pressed, id, controls, children }) {
  // disabled takes precedence over active — an "active but disabled" pill should
  // clearly look disabled (e.g. PD that was pre-selected but no longer fits).
  // dimmed de-emphasizes a selectable pill (dashed border, muted text).
  const style = disabled
    ? "border-dashed border-border/40 text-muted-foreground/30 cursor-not-allowed bg-muted/20 line-through decoration-muted-foreground/30"
    : active
      ? "border-vllm-blue bg-vllm-blue/5 text-foreground ring-1 ring-vllm-blue/20 shadow-sm"
      : dimmed
        ? "border-dashed border-border/60 text-muted-foreground/50 hover:text-muted-foreground hover:border-muted-foreground/30"
        : "border-border text-muted-foreground hover:text-foreground hover:border-muted-foreground/40 hover:bg-muted/30";
  const btn = (
    <button
      id={id}
      aria-controls={controls}
      onClick={onClick}
      disabled={disabled}
      aria-disabled={disabled}
      aria-pressed={pressed}
      aria-label={typeof title === "string" ? title : undefined}
      className={`inline-flex items-center rounded-lg border px-2.5 py-1.5 text-xs transition-all ${style} ${disabled ? "pointer-events-none" : ""}`}
    >
      {children}
    </button>
  );
  // A natively-disabled button swallows pointer events, so Radix tooltips
  // never open on it — exactly the pills whose "why is this disabled"
  // explanation matters most. The span wrapper is the hoverable/focusable
  // trigger (the button itself gets pointer-events-none above).
  const trigger = disabled ? (
    <span tabIndex={0} className="inline-flex rounded-lg cursor-not-allowed">{btn}</span>
  ) : btn;
  return title ? <InfoTip content={title}>{trigger}</InfoTip> : trigger;
}

// One paste-runnable script that provisions Mooncake's config file(s): it
// exports the path vars (respecting values already set in the environment),
// then writes each JSON via unquoted heredoc — sizing/NIC notes render as
// leading # lines. Shared by the KV-store and PD blocks so the heredocs live
// on a single "Mooncake Config" tab instead of repeating on every tab that
// consumes the files.
function buildMooncakeConfigsCommand(config, note, store) {
  const noteLines = (n) =>
    n ? `${String(n).trimEnd().split("\n").map((l) => `# ${l}`).join("\n")}\n` : "";
  const exports = [
    "export MOONCAKE_CONFIG_PATH=${MOONCAKE_CONFIG_PATH:-/etc/mooncake/mooncake_vllm_config.json}",
    ...(store?.config
      ? ["export MOONCAKE_STORE_CONFIG_PATH=${MOONCAKE_STORE_CONFIG_PATH:-/etc/mooncake/mooncake_store_config.json}"]
      : []),
  ].join("\n");
  const parts = [
    exports,
    `${noteLines(note)}cat > $MOONCAKE_CONFIG_PATH <<EOF\n${JSON.stringify(config || {}, null, 2)}\nEOF`,
  ];
  if (store?.config) {
    parts.push(`${noteLines(store.note)}cat > $MOONCAKE_STORE_CONFIG_PATH <<EOF\n${JSON.stringify(store.config, null, 2)}\nEOF`);
  }
  return parts.join("\n\n");
}

// Shared tab strip for the command blocks. `tabs`: [{ id, label, step? }] —
// `step` renders a dimmed launch-order number, making the left-to-right
// sequence explicit instead of implied by tab order. Implements the ARIA tabs
// pattern with roving focus (arrow keys move the selection).
function CommandTabs({ tabs, current, onSelect }) {
  const refs = useRef({});
  const onKeyDown = (e) => {
    const idx = Math.max(0, tabs.findIndex((t) => t.id === current));
    let next = null;
    if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
    else if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
    else if (e.key === "Home") next = tabs[0];
    else if (e.key === "End") next = tabs[tabs.length - 1];
    if (next) {
      e.preventDefault();
      onSelect(next.id);
      refs.current[next.id]?.focus();
    }
  };
  return (
    <div
      role="tablist"
      aria-label="Launch steps"
      onKeyDown={onKeyDown}
      className="flex flex-wrap gap-0.5 bg-foreground/5 rounded-md p-0.5"
    >
      {tabs.map((t) => (
        <button
          key={t.id}
          ref={(el) => { refs.current[t.id] = el; }}
          role="tab"
          aria-selected={current === t.id}
          tabIndex={current === t.id ? 0 : -1}
          onClick={() => onSelect(t.id)}
          className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${current === t.id ? "bg-foreground/10 text-[var(--command-fg)]" : "text-[var(--command-fg)]/50 hover:text-[var(--command-fg)]/80"
            }`}
        >
          {t.step != null && (
            <span className="font-mono tabular-nums opacity-45 mr-1">{t.step}·</span>
          )}
          {t.label}
        </button>
      ))}
    </div>
  );
}

// Peel the leading `#` lines off a rendered command so they can be shown in the
// dimmed comment area instead of the bright command body — a `#` line is context,
// not something the reader types. Callers keep the un-split string for Copy so
// the pasted script stays self-explanatory.
function splitLeadingComments(command) {
  const lines = String(command ?? "").split("\n");
  let i = 0;
  while (i < lines.length && lines[i].trimStart().startsWith("#")) i++;
  return { comments: lines.slice(0, i).join("\n"), body: lines.slice(i).join("\n") };
}

// One command, two contrast levels: leading `#` context dimmed like a prelude,
// the executable body at full strength. Used by every command block so a
// docker-run prerequisite or a companion's comments read the same everywhere.
// Copy buttons stay wired to the unsplit string — see each block's fullScript.
function CommandBody({ command }) {
  const { comments, body } = splitLeadingComments(command);
  return (
    <>
      {comments && (
        <div className="px-4 pt-2 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug whitespace-pre overflow-x-auto">
          {comments}
        </div>
      )}
      <pre className="px-4 py-3 text-[13px] text-[var(--command-fg)] font-mono leading-relaxed whitespace-pre overflow-x-auto">
        <ShellCode>{body}</ShellCode>
      </pre>
    </>
  );
}

function HardwareNote({ note }) {
  if (!note) return null;
  const cfg = typeof note === "string" ? { body: note } : (note || {});
  const title = cfg.title || "Hardware note";
  const body = cfg.body || cfg.description || "";
  const link = cfg.link || null;
  return (
    <div className="mx-4 mt-3 rounded-lg border border-vllm-blue/25 bg-vllm-blue/10 px-3 py-2 text-[11px] leading-snug">
      <div className="flex items-start gap-2">
        <Info size={13} className="mt-0.5 shrink-0 text-vllm-blue" />
        <div className="space-y-1">
          <p className="font-semibold text-[var(--command-fg)]">{title}</p>
          {body && <p className="text-[var(--command-fg)]/65">{body}</p>}
          {link?.href && (
            <a
              href={link.href}
              className="inline-flex text-[11px] font-medium text-vllm-blue hover:underline"
            >
              {link.label || "Read guide"}
            </a>
          )}
        </div>
      </div>
    </div>
  );
}

// Everything with the command that follows the selection: the hardware
// note, then `notes` (titles listed, bodies on demand).
function CommandNote({ note }) {
  if (!note) return null;
  const { hardware, notes = [] } = note;
  return (
    <>
      {hardware && <HardwareNote note={hardware} />}
      {notes.length > 0 && (
        <details className="group/notes mx-4 mt-3 rounded-lg border border-vllm-blue/25 bg-vllm-blue/10 text-[11px] leading-snug">
          <summary className="flex cursor-pointer list-none items-start gap-2 px-3 py-2 [&::-webkit-details-marker]:hidden">
            <Info size={13} className="mt-0.5 shrink-0 text-vllm-blue" />
            <span className="min-w-0 flex-1">
              <span className="font-semibold text-[var(--command-fg)]">
                {notes.length === 1 ? "1 note" : `${notes.length} notes`} for this configuration
              </span>
              <span className="text-[var(--command-fg)]/55 group-open/notes:hidden"> · {notes.map((n) => n.title || "Note").join(" · ")}</span>
            </span>
            <ChevronDown size={13} className="mt-0.5 shrink-0 text-[var(--command-fg)]/50 transition-transform group-open/notes:rotate-180" />
          </summary>
          <div className="space-y-2.5 border-t border-vllm-blue/20 px-3 py-2.5 pl-8">
            {notes.map((n, i) => (
              <div key={i}>
                {n.title && <p className="font-semibold text-[var(--command-fg)]">{n.title}</p>}
                <div className="command-note-md">{n.body}</div>
              </div>
            ))}
          </div>
        </details>
      )}
    </>
  );
}

function PoolStartupCheck({ command, hasCheck = true }) {
  return <details className="px-4 pt-2 text-[11px] text-[var(--command-fg)]/70">
    <summary className="cursor-pointer">Environment{hasCheck && " and read-only config check"} (included in Copy)</summary>
    <pre className="mt-2 overflow-x-auto font-mono"><ShellCode>{command}</ShellCode></pre>
  </details>;
}

function SingleCommandBlock({ collapsible = false, command, env, setup, pool, companions, verifyCmd, benchCmd, statusHeader, installMode, dockerMeta, configSummary, endpointsControls, commandNote, onCopy }) {
  const [tab, setTab] = useState("vllm");
  // The `docker pull` for the image lives in the Install block above.
  const isXpu = !!dockerMeta?.isXpu;
  const isDocker = !pool && installMode === "docker";
  // Docker mode: env vars fold into `-e` flags inside the wrapped `docker run`,
  // so there's no separate prelude (the `docker pull` lives in the Install
  // block tabs above). Pip mode: prelude = `export KEY=VAL` lines.
  const preludeBase = isDocker ? "" : envToExports(env);
  // XPU pip mode sources oneAPI on the host first; in docker mode the wrapper
  // sources it inside the container, so no host prelude is needed. A KV
  // Offload option's `setup` runs after the exports (so it sees them) and
  // right before `vllm serve`; synthesis ends it with `&&`, so a failing
  // setup stops the launch.
  const prelude = [
    isXpu && !isDocker ? "source /opt/intel/oneapi/setvars.sh" : "",
    preludeBase,
    !isDocker && setup ? setup : "",
  ].filter(Boolean).join("\n");
  const displayCommand = isDocker
    ? buildDockerRun({ ...dockerMeta, command, env })
    : command;
  // A companion process may ride along (`companions[]` from resolveCommand —
  // a feature's `companion:` or the active kv_offload option's, e.g.
  // LMCache's `lmcache server`). When any are active the block grows a
  // PD-style tab bar in LAUNCH ORDER — companions sit LEFT of vLLM Serve
  // because they must be running before it starts, unless one marks itself
  // `after` (a router that fronts the engine it proxies). With none, the
  // classic single-command layout renders untouched.
  const hasCompanions = Array.isArray(companions) && companions.length > 0;
  const preCompanions = hasCompanions ? companions.filter((c) => !c.after) : [];
  const postCompanions = hasCompanions ? companions.filter((c) => c.after) : [];
  // Falls back to the vLLM view when the selected companion's source was
  // toggled off (stale tab state).
  const activeCompanion = hasCompanions && tab !== "vllm"
    ? companions.find((c) => c.feature === tab) || null
    : null;
  // When a companion (dis)appears — the user toggled its option — jump to the
  // leftmost tab so the launch sequence reads left to right from step 1.
  const companionIds = hasCompanions ? companions.map((c) => c.feature).join(",") : "";
  useEffect(() => {
    setTab(preCompanions.length ? preCompanions[0].feature : "vllm");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [companionIds]);
  // Companions are host-side helper binaries (not `vllm serve`), so they get
  // neither the docker-run wrapper nor the env prelude.
  const activePrelude = activeCompanion || pool ? "" : prelude;
  // Leading # lines render in the dimmed comment area (same treatment as a
  // companion's description line); the bright pre keeps only the executable
  // body. Applies to both sources: a companion's own comments and the
  // `hf download` prerequisite buildDockerRun prepends for a local-path
  // checkpoint. Copy still grabs comments + body.
  const rawActive = activeCompanion ? String(activeCompanion.command) : displayCommand;
  // A setup ending in `&&` chains straight into the command (no blank line).
  const fullScript = activePrelude
    ? `${activePrelude}${activePrelude.endsWith("&&") ? "\n" : "\n\n"}${rawActive}`
    : rawActive;
  const script = (
    <>
      {activePrelude && (
        <pre className="px-4 pt-3 pb-1 text-[12px] text-[var(--command-fg)]/70 font-mono leading-relaxed whitespace-pre overflow-x-auto">
          <ShellCode>{activePrelude}</ShellCode>
        </pre>
      )}
      {!activeCompanion && pool && <PoolStartupCheck command={pool.preflight_command} />}
      <CommandBody command={activeCompanion ? rawActive : pool?.launch_command || rawActive} />
    </>
  );
  const actions = (
    <div className="flex items-center gap-1.5 shrink-0">
      <CopyButton text={fullScript} onCopy={onCopy} />
      <PopoverButton label="cURL" code={verifyCmd} icon={Terminal} disabled={!!activeCompanion} disabledNote="Clients talk to the vLLM server — cURL & Bench live on the vLLM Serve tab." />
      <PopoverButton label="Bench" code={benchCmd} icon={Gauge} disabled={!!activeCompanion} disabledNote="Clients talk to the vLLM server — cURL & Bench live on the vLLM Serve tab." />
      {endpointsControls}
    </div>
  );
  return (
    <div>
      {hasCompanions ? (
        <>
          <div className="px-4 pt-3 pb-1">
            {statusHeader || (
              <span className="text-[11px] text-[var(--command-fg)]/55 font-mono">
                {configSummary}
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center justify-between px-4 pt-2 gap-x-3 gap-y-2">
            <CommandTabs
              tabs={[
                ...preCompanions.map((c) => ({ id: c.feature, label: c.label })),
                { id: "vllm", label: "vLLM Serve" },
                ...postCompanions.map((c) => ({ id: c.feature, label: c.label })),
              ].map((t, i) => ({ ...t, step: i + 1 }))}
              current={activeCompanion ? activeCompanion.feature : "vllm"}
              onSelect={setTab}
            />
            {actions}
          </div>
        </>
      ) : (
        <div className="flex flex-wrap items-center justify-between px-4 pt-3 gap-x-3 gap-y-2">
          {statusHeader || (
            <span className="text-[11px] text-[var(--command-fg)]/55 font-mono">
              {configSummary}
            </span>
          )}
          {actions}
        </div>
      )}
      {activeCompanion?.description && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug">
          # {activeCompanion.description}
        </div>
      )}
      {!activeCompanion && <CommandNote note={commandNote} />}
      {collapsible ? (
        <details className="group/script">
          <summary className="flex items-center gap-2 cursor-pointer px-4 py-3 text-xs text-[var(--command-fg)]">
            <ChevronDown size={14} className="group-open/script:rotate-180" />
            Launch command
          </summary>
          {script}
        </details>
      ) : script}
    </div>
  );
}

function InstallBlock({ recipe, variant, dockerMeta, installMode, setInstallMode, dockerCudaVariant, setDockerCudaVariant, altCudaSuffix, extraMinVersion = null, hwInstall = null, dockerHidden: dockerHiddenOverride = false }) {
  // Collapsible install reference. Shows the one-time setup step for the
  // active mode — `uv pip install vllm …` in pip mode, `docker pull <image>`
  // in docker mode. The active tab mirrors the command card's mode toggle
  // and vice versa, so switching from either place keeps them in sync.
  // The actual `docker run` (or `vllm serve`) lives in the command card below.
  // Per-recipe overrides via `model.install.{pip,docker}`:
  //   false              → hide that tab entirely
  //   { command, note }  → override the generated one-liner and/or show a note
  const install = resolveInstall(recipe, variant);
  const pipCfg = install.pip;
  const dockerCfg = install.docker;
  const pipHidden = pipCfg === false;
  // This hardware's own pip command outranks every recipe-wide install setting.
  const hwPip = hwPipOverride(hwInstall);
  const dockerHidden = !dockerMeta.dockerEnabled || dockerHiddenOverride;
  const [open, setOpen] = useState(false);
  const { isAmd, isTpu, isXpu, isIntel, isNpu, isPpu, isHcu, image: dockerImage, brandKey, cudaMap, cu129Image } = dockerMeta;
  // Intel CPU is a first-class backend in computeDockerMeta. Keep XPU
  // distinct even though it is also Intel hardware.
  const isCpu = isIntel && !isXpu;
  // A variant may require a newer vLLM than the recipe baseline (e.g. the DSpark
  // checkpoint needs 0.25.0, currently nightly). Take the higher version and OR
  // the nightly flag so the Install block reflects the selected checkpoint.
  // extraMinVersion: a deployment-level floor beyond recipe/variant — e.g.
  // the active Mooncake kv_store YAML's min_vllm_version (connector ships
  // in 0.21.0+), so the Install header never understates the requirement.
  const minV = maxVersion(maxVersion(recipe.model?.min_vllm_version, variant?.min_vllm_version), extraMinVersion);
  // Omni recipes are served by vLLM-Omni, a fast-moving companion package that
  // tracks vLLM nightly (Wan2.2 even pins a git commit). Surface it next to the
  // vLLM version so users know the generation path needs nightly wheels.
  const isOmni = recipe.meta?.tasks?.includes("omni");

  // When a recipe's min_vllm_version hasn't shipped yet (cutting-edge models
  // that landed after the last stable release), `model.nightly_required: true`
  // swaps the default pip command to the nightly wheel index and surfaces a
  // pill in the Install header. Manual `install.pip.command` overrides still
  // win — this flag only affects the default.
  const nightlyRequired = recipe.model?.nightly_required === true || variant?.nightly_required === true;
  const nightlyPip = nightlyRequired ? nvidiaNightlyPipInstall(minV) : null;
  // A CUDA map narrows the toggle to the builds the recipe actually declares.
  // A single-key map (e.g. K3's cu130-only preview image) has nothing to
  // toggle: hide the selector and pin the docker tag to the one published build.
  const cudaMapKeys = cudaMap ? ["cu130", "cu129"].filter((k) => k in cudaMap) : null;
  const singleCudaBuild = cudaMapKeys && cudaMapKeys.length === 1 ? cudaMapKeys[0] : null;
  const singleCudaLabel = singleCudaBuild === "cu129" ? "CUDA 12.9 (cu129)" : "CUDA 13 (cu130)";
  const defaultPipCmd = isAmd
    ? `uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm --extra-index-url https://wheels.vllm.ai/rocm`
    : isCpu
      ? nightlyRequired
        ? `uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
uv pip install vllm \\
  --extra-index-url https://wheels.vllm.ai/nightly/cpu \\
  --index-strategy first-index \\
  --torch-backend cpu`
        : `uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
export VLLM_VERSION=$(curl -sI https://github.com/vllm-project/vllm/releases/latest | sed -n 's|^[Ll]ocation: .*/tag/v||p' | tr -d '\\r')
uv pip install https://github.com/vllm-project/vllm/releases/download/v$VLLM_VERSION/vllm-$VLLM_VERSION+cpu-cp38-abi3-manylinux_2_39_x86_64.whl \\
  --torch-backend cpu`
      : nightlyPip?.command ?? `uv venv
source .venv/bin/activate
uv pip install -U vllm --torch-backend auto`;
  const pipCmd = hwPip?.command || pipCfg?.command || defaultPipCmd;
  const pipNote = hwPip ? hwPip.note : pipCfg?.note ||
    (isCpu
      ? nightlyRequired
        ? "Intel/AMD x86 CPU nightly wheels use the dedicated /nightly/cpu index and PyTorch CPU backend."
        : `Intel/AMD x86 CPU release wheels are published separately from CUDA wheels; the command follows the official vLLM CPU pre-built-wheel flow. Since v0.30.0 they are manylinux_2_39 builds, which need glibc 2.39+ (e.g. Ubuntu 24.04+)${dockerHidden ? "." : "; on older distros use the Docker tab."}`
      : isAmd ? undefined : nightlyPip?.note);

  // Docker install step is just the image pull; the `docker run` that actually
  // serves the model is rendered in the main command block below. A YAML
  // override at `model.install.docker.command` still wins for recipes that
  // need a custom build step. The CUDA-version selector (below, next to Copy)
  // drives the tag suffix for NVIDIA; AMD / TPU / XPU pull a single image.
  const defaultDockerCmd = `docker pull ${dockerImage}`;
  const dockerCmd = dockerCfg?.command || defaultDockerCmd;
  const defaultDockerNote = isHcu
    ? "Hygon HCU/DTK image. The generated command mounts /dev/kfd, /dev/dri and the host hyhal libraries; use the explicitly qualified image, not a generic CUDA or ROCm build."
    : isTpu
    ? "TPU builds are published by vllm-project/tpu-inference. See the Trillium and Ironwood tpu-recipes for pinned image tags and exact deployment flags."
    : isXpu
      ? "Intel XPU image. The entrypoint initializes oneAPI automatically."
    : isNpu
      ? "Ascend NPU image. The generated docker run bind-mounts `/dev/davinci*` and the host driver at `/usr/local/Ascend/driver` (including HCCL topo files)."
    : isAmd
      ? undefined
    : isCpu
      ? "Intel/AMD x86 CPU image; no CUDA runtime is required."
      : cudaMap
        ? singleCudaBuild
          ? `This tag is published as a ${singleCudaLabel} build only${singleCudaBuild === "cu130" ? " — the host needs an r580+ NVIDIA driver" : ""}.`
          : "This recipe ships paired CUDA-tagged images. Pick `cu129` for CUDA 12.9 hosts or `cu130` for CUDA 13."
        : !dockerImage?.startsWith("vllm/vllm-openai:")
          ? undefined
          : cu129Image
            ? `Default tag ships CUDA 13 (r580+ NVIDIA driver). On a CUDA 12.9 host, switch to cu129 for \`${cu129Image.split(":")[1]}\`.`
            : `This tag ships CUDA 13 only — the host needs an r580+ NVIDIA driver. vLLM publishes no CUDA 12.9 build after v${LAST_CU129_RELEASE}.`;
  const buildVersion = dockerMeta.vllmVersion;
  const dockerNote = hwInstall?.docker?.note || (buildVersion ? undefined : (dockerCfg?.note || defaultDockerNote));
  // Show the CUDA selector on the docker tab when we're on NVIDIA, the user
  // isn't supplying a full override command (which already bakes in a
  // specific tag), and a CUDA 12.9 build actually exists: a two-key CUDA map,
  // or an upstream tag with a published `-cu129` sibling (releases up to
  // v0.32.0 — never nightly). Pip never shows it: stable uses
  // `--torch-backend auto`, which detects the host CUDA, and the nightly
  // index is cu130-only.
  const showCudaSelector =
    brandKey === "nvidia" &&
    !isNpu &&
    !singleCudaBuild &&
    !dockerCfg?.command &&
    installMode === "docker" &&
    (cudaMap ? dockerImage?.startsWith("vllm/") : !!cu129Image);

  // TPU has no pip wheel — hide the pip tab regardless of recipe-wide overrides.
  // Intel XPU is validated via the official `vllm-openai-xpu` Docker image;
  // `hwInstall.pip: false` is the per-GPU form of the same statement. Only this
  // hardware's own pip command brings the tab back.
  const effectivePipHidden = !hwPip && (pipHidden || isTpu || isXpu || hwInstall?.pip === false);
  const dockerLabel = isHcu ? "Docker (HCU/DTK)" : isPpu ? "Docker (SAIL)" : isTpu ? "Docker (TPU)" : isXpu ? "Docker (XPU)" : isNpu ? "Docker (Ascend)" : isAmd ? "Docker (ROCm)" : isCpu ? "Docker (CPU)" : "Docker";
  const tabs = [
    !effectivePipHidden && {
      id: "pip",
      label: isAmd ? "pip / uv (ROCm)" : isCpu ? "pip / uv (CPU)" : "pip / uv",
      code: pipCmd,
      note: pipNote,
    },
    !dockerHidden && {
      id: "docker",
      label: dockerLabel,
      code: dockerCmd,
      note: dockerNote,
    },
  ].filter(Boolean);
  if (tabs.length === 0) return null;
  const active = tabs.find((t) => t.id === installMode) || tabs[0];
  const summary = tabs.map((t) => (t.id === "pip" ? "pip" : "Docker")).join(" / ");
  // The recipe's vLLM floor and nightly state describe the stock install; a
  // hardware's own command brings its own vLLM (a plugin may pin another).
  const hwPipActive = hwPip && active.id === "pip";
  const customBuildActive = buildVersion && active.id === "docker";

  return (
    <div className="rounded-2xl overflow-hidden bg-[var(--command-bg)] border border-border">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-3 px-4 py-2.5 text-left hover:bg-white/[0.02] transition-colors"
      >
        <Package size={12} className="text-[var(--command-fg)]/50 shrink-0" />
        <span className="text-[11px] font-semibold text-[var(--command-fg)]/70 uppercase tracking-widest">Install</span>
        <span className="text-[11px] text-[var(--command-fg)]/40 font-mono">
          {!hwPipActive && <>{customBuildActive ? `vLLM ${buildVersion}` : `vLLM${minV ? ` ${minV}+` : ""}${isOmni ? " · vLLM-Omni nightly" : ""}`} · </>}{brandKey === "apple" ? "Metal" : isHcu ? "HCU/DTK" : isPpu ? "SAIL" : isTpu ? "TPU" : isXpu ? "XPU" : isNpu ? "Ascend" : isAmd ? "ROCm" : isCpu ? "CPU" : "CUDA"}
        </span>
        {nightlyRequired && !hwPipActive && !customBuildActive && (
          <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400 border border-amber-500/30 uppercase tracking-wider">
            nightly
          </span>
        )}
        <span className="text-[11px] text-[var(--command-fg)]/40 ml-auto">
          {open ? "hide" : summary}
        </span>
        <ChevronDown
          size={14}
          className={`text-[var(--command-fg)]/50 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <div className="border-t border-[var(--command-fg)]/10">
          <div className="flex items-center justify-between px-4 pt-3">
            <div className="flex gap-0.5 bg-foreground/5 rounded-md p-0.5">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setInstallMode(t.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${active.id === t.id ? "bg-foreground/10 text-[var(--command-fg)]" : "text-[var(--command-fg)]/50 hover:text-[var(--command-fg)]/80"
                    }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2">
              {showCudaSelector && (
                <div className="flex gap-0.5 bg-foreground/5 rounded-md p-0.5">
                  {[
                    { id: "default", label: "default" },
                    { id: altCudaSuffix, label: altCudaSuffix },
                  ].map((v) => (
                    <button
                      key={v.id}
                      onClick={() => setDockerCudaVariant(v.id)}
                      title={
                        v.id === "cu129"
                          ? "Legacy CUDA 12.9 build"
                          : v.id === "cu130"
                            ? "CUDA 13 build"
                            : cudaMap
                              ? "Recipe-recommended tag for this hardware"
                              : "Base tag — CUDA 13"
                      }
                      className={`px-2 py-0.5 text-[11px] font-mono rounded transition-colors ${
                        dockerCudaVariant === v.id
                          ? "bg-foreground/10 text-[var(--command-fg)]"
                          : "text-[var(--command-fg)]/50 hover:text-[var(--command-fg)]/80"
                      }`}
                    >
                      {v.label}
                    </button>
                  ))}
                </div>
              )}
              <CopyButton text={active.code} />
            </div>
          </div>
          {active.note && (
            <div className="px-4 pt-2 text-[11px] text-[var(--command-fg)]/55 leading-snug">
              # {active.note}
            </div>
          )}
          <pre className="px-4 py-3 text-[13px] text-[var(--command-fg)] font-mono leading-relaxed whitespace-pre overflow-x-auto">
            <ShellCode>{active.code}</ShellCode>
          </pre>
        </div>
      )}
    </div>
  );
}

function DependenciesBlock({ deps }) {
  // Copy-all only includes required entries — optional ones often target a
  // different platform (e.g. AMD ROCm in a recipe with NVIDIA-only kernels),
  // so blindly copy-pasting everything would mix incompatible installs.
  const requiredDeps = deps.filter((d) => !d.optional);
  const requiredCommands = requiredDeps.map((d) => d.command).join("\n");
  const requiredCount = requiredDeps.length;
  const optionalCount = deps.length - requiredCount;
  return (
    <div className="rounded-2xl overflow-hidden bg-[var(--command-bg)] border border-border">
      <div className="flex items-center justify-between px-4 pt-3 gap-3">
        <span className="text-[11px] text-[var(--command-fg)]/50 font-mono flex flex-wrap items-center gap-x-1.5 whitespace-nowrap">
          <Package size={11} /> extra install
          {requiredCount > 0 && <span className="text-[var(--command-fg)]/40">· {requiredCount} required</span>}
          {optionalCount > 0 && <span className="text-[var(--command-fg)]/40">· {optionalCount} optional</span>}
        </span>
        <CopyButton text={requiredCommands} />
      </div>
      <div className="px-4 py-3 text-[13px] font-mono leading-relaxed overflow-x-auto space-y-2">
        {deps.map((d, i) => (
          <div key={i} className={d.optional ? "opacity-50" : undefined}>
            {d.note && (
              <div className="text-[var(--command-fg)]/45 text-[11px] leading-snug mb-0.5">
                {d.optional && (
                  <span className="inline-flex items-center rounded px-1 py-px mr-1.5 align-[1px] text-[9px] font-semibold uppercase tracking-wider bg-foreground/10 text-[var(--command-fg)]/60">
                    Optional
                  </span>
                )}
                <span># {d.note}</span>
              </div>
            )}
            <div className="text-[var(--command-fg)] whitespace-pre"><ShellCode>{d.command}</ShellCode></div>
          </div>
        ))}
      </div>
    </div>
  );
}

function MultiNodeBlock({ result, verifyCmd, benchCmd, statusHeader, installMode, dockerMeta, configSummary, endpointsControls, commandNote, onCopy }) {
  const [tab, setTab] = useState("head");
  const isDocker = installMode === "docker";
  const wrap = (cmd) =>
    isDocker
      ? buildDockerRun({ ...dockerMeta, command: cmd, env: result.env, hostNetwork: !!result.instanceTopology })
      : cmd;
  // One tab per node: Head (rank 0) then every follower rank, each with its own
  // --node-rank / --data-parallel-start-rank. `workerCommands` carries them all;
  // the singular `workerCommand` is the pre-per-rank fallback.
  const workerCommands = result.workerCommands
    || (result.workerCommand ? [result.workerCommand] : []);
  const tabs = [
    { id: "head", label: "Head", command: wrap(result.headCommand) },
    ...workerCommands.map((cmd, i) => ({
      id: `worker${i + 1}`,
      label: `Node ${i + 1}`,
      command: wrap(cmd),
    })),
  ];
  // A shrinking node count can strand the selected tab (Node 3 → 2 nodes).
  const active = tabs.find((t) => t.id === tab) || tabs[0];
  // Docker mode folds env into `-e` flags inside `docker run`, so no
  // separate prelude here. Pip mode keeps the `export KEY=VAL` prelude.
  const prelude = isDocker ? "" : envToExports(result.env);
  const fullScript = prelude ? `${prelude}\n\n${active.command}` : active.command;
  return (
    <div>
      <div className="px-4 pt-3 pb-1">
        {statusHeader || (
          <span className="text-[11px] text-[var(--command-fg)]/55 font-mono">
            {configSummary}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between px-4 pt-2 gap-x-3 gap-y-2">
        <CommandTabs tabs={tabs} current={active.id} onSelect={setTab} />
        <div className="flex items-center gap-1.5 shrink-0">
          <CopyButton text={fullScript} onCopy={onCopy} />
          <PopoverButton label="cURL" code={verifyCmd} icon={Terminal} disabled={active.id !== "head"} disabledNote="Clients connect to the head node — cURL & Bench live on the Head tab." />
          <PopoverButton label="Bench" code={benchCmd} icon={Gauge} disabled={active.id !== "head"} disabledNote="Clients connect to the head node — cURL & Bench live on the Head tab." />
          {endpointsControls}
        </div>
      </div>
      <CommandNote note={commandNote} />
      {prelude && (
        <pre className="px-4 pt-3 pb-1 text-[12px] text-[var(--command-fg)]/70 font-mono leading-relaxed whitespace-pre overflow-x-auto">
          <ShellCode>{prelude}</ShellCode>
        </pre>
      )}
      <CommandBody command={active.command} />
      <div className="px-4 pb-3 text-[11px] text-[var(--command-fg)]/45 font-mono leading-snug">
        # Set $HEAD_IP to the rank-0 node&apos;s IP, then run each tab&apos;s command on its corresponding node.
      </div>
    </div>
  );
}

// Chooser for a pool step that repeats per host, file or service.
function PoolStepPick({ label, value, options, onChange, hint }) {
  if (options.length < 2) return null;
  return (
    <label className="flex items-center gap-2 px-4 pt-2 text-[11px] text-[var(--command-fg)]/70">
      {label}
      <select value={value} onChange={(event) => onChange(event.target.value)}
        className="rounded border border-[var(--command-fg)]/20 bg-[var(--command-bg)] px-2 py-1 font-mono">
        {options.map((option) => <option key={option.key} value={option.key}>{option.name}</option>)}
      </select>
      {hint}
    </label>
  );
}

function PdClusterBlock({ result, verifyCmd, benchCmd, statusHeader, onRankChange, onInstanceChange, onPoolModeChange, installMode, dockerMeta, configSummary, endpointsControls, commandNote, onCopy }) {
  // Tabs: Prefill · Decode · Router.
  // Each pool (prefill/decode) now carries its own `nodes`, `parallelism`,
  // `dpSize`, `poolGpus` meta — rendered above the command so the reader
  // knows the pool's topology and which node's distinct command is selected.
  const layout = result.pdLaunch;
  const stages = layout && poolStageTabs(layout, result);
  // A pool preset can precede its workers with containers, pool configuration
  // files and a pool service. They become the first numbered steps.
  const containerHosts = useMemo(() => (attachPoolContainers(layout, dockerMeta, dockerMetaForDevices)?.steps?.container?.hosts || [])
    .filter((host) => host.command), [layout, dockerMeta]);
  const poolConfig = layout?.steps?.config || [];
  const poolWarning = poolConfig.find((step) => step.warning)?.warning;
  const poolService = (layout?.steps?.service || []).filter((step) => step.command);
  const [containerHostId, setContainerHostId] = useState("");
  const [configId, setConfigId] = useState("");
  const [serviceId, setServiceId] = useState("");
  const containerHost = containerHosts.find((host) => host.host === containerHostId) || containerHosts[0];
  const configKey = (step) => step.host + ":" + step.id;
  const config = poolConfig.find((step) => configKey(step) === configId) || poolConfig[0];
  const configView = config && poolConfigView(config);
  const service = poolService.find((step) => step.id === serviceId) || poolService[0];
  const [tab, setTab] = useState("");
  const [processId, setProcessId] = useState("");
  const isDynamo = result.orchestrator === "dynamo";
  const isSmg = result.orchestrator === "smg";
  // Dynamo workers launch via `python3 -m dynamo.vllm`, which the
  // vllm-openai image's `vllm serve` entrypoint can't wrap — render them
  // pip-style (install hint above) regardless of install mode.
  const isDocker = installMode === "docker" && !isDynamo && !layout;
  // Prefill/decode use the vLLM image. SMG has its own CPU-only router
  // image; vllm-router keeps its pip command and install hint.
  const routerDocker = isDocker && result.router.dockerCommand;
  const quoteWorkerEnv = !!(result.prefill.instanceCount || result.decode.instanceCount);
  const deviceUnit = dockerMeta.isNpu ? "NPU" : "GPU";
  const wrap = ({ command, env, devices }) =>
    isDocker
      ? buildDockerRun({ ...dockerMetaForDevices(dockerMeta, devices), command, env, quoteEnv: quoteWorkerEnv, setupCommand: result.workerDockerSetup,
        // The deployment supplies host networking for RDMA or structured PD workers.
        hostNetwork: result.transport === "grpc" || !!result.kvConnector?.docker?.host_network,
        extraFlags: result.kvConnector?.docker?.flags || [] })
      : command;
  // Mooncake composed into PD (result.mooncake): a "Mooncake Config" tab
  // (launch step 0) writes the shared config file(s) once — every
  // prefill/decode node reads them via $MOONCAKE_CONFIG_PATH — then
  // master/(store) tabs follow in launch order. Same conventions as
  // KvStoreLbBlock.
  const mc = result.mooncake;
  // With Mooncake composed in, the tabs become a real launch sequence
  // (config → master → (store) → pools → router), so they get step numbers.
  // Plain PD keeps unnumbered tabs — prefill/decode have no strict order.
  const preparation = [
    ...(containerHost ? [{
      id: "pool_container", label: "Container", command: containerHost.command, env: {},
      description: `Run on host ${containerHost.host} before the other steps. The remaining steps run inside this container.`,
    }] : []),
    ...(config ? [{
      id: "pool_config", label: "Pool Config", command: configView.text, env: {},
      description: configView.description,
    }] : []),
    ...(service ? [{
      id: "pool_service", label: "Pool Service", command: service.command, env: {},
      description: `Run on ${service.host} after Pool Config, before the workers.${service.description ? " " + service.description : ""}`,
    }] : []),
    ...(mc ? [{
      id: "mc_config", label: "Mooncake Config",
      command: buildMooncakeConfigsCommand(mc.config, mc.configNote, mc.store), env: {},
      description: `Run once on every node (${result.sharedNode ? "shared worker" : "prefill + decode"}${mc.store ? " + store node" : ""}) before the steps to the right — they read these files via $MOONCAKE_CONFIG_PATH${mc.store ? " / $MOONCAKE_STORE_CONFIG_PATH" : ""}.`,
    }] : []),
    ...(mc ? [{ id: "mc_master", label: "Mooncake Master", command: mc.master.command, env: {}, description: mc.master.description }] : []),
    ...(mc?.store ? [{ id: "mc_store", label: "Mooncake Store", command: mc.store.command, env: {}, description: mc.store.description }] : []),
    // Dynamo: the etcd control plane comes first in the sequence.
    ...(isDynamo && result.infra ? [{ id: "dyn_infra", label: result.infra.label, command: result.infra.command, env: {}, description: result.infra.description }] : []),
  ];
  const launch = stages || [
    { id: "prefill", label: "Prefill", command: wrap(result.prefill), env: result.prefill.env, meta: result.prefill },
    { id: "decode", label: "Decode", command: wrap(result.decode), env: result.decode.env, meta: result.decode },
    { id: "router", label: result.router.label || "Router", command: routerDocker || result.router.command, env: result.router.env || {}, install: routerDocker ? null : result.router.install, isRouter: true },
    ...(result.registration ? [{ id: "registration", ...result.registration, env: {}, isRouter: true }] : []),
  ];
  const tabs = [...preparation, ...launch].map((item, index) => mc || isDynamo || isSmg || layout
    ? { ...item, step: item.stageIndex == null ? index + 1 : preparation.length + item.stageIndex + 1 }
    : item);
  // When Mooncake is toggled on/off, jump to the leftmost tab so the launch
  // sequence reads left to right (same behavior as SingleCommandBlock's
  // companion tabs).
  const firstTab = tabs[0].id;
  useEffect(() => {
    setTab(firstTab);
  }, [firstTab, isDynamo, isSmg]);
  const active = tabs.find((t) => t.id === tab) || tabs[0];
  const stageNode = active.nodes?.find((node) => node.host === active.meta.host) || active.nodes?.[0];
  const processes = stageNode?.processes;
  const worker = processes?.find((p) => p.id === processId) || processes?.[0];
  // Docker mode folds env into `-e` flags inside `docker run` for prefill /
  // decode, so no prelude there. Router (and pip mode) keep the export-style
  // env lines (the SMG container command needs no environment prelude).
  const prelude = worker || (isDocker && !active.isRouter) ? "" : envToExports(active.env, quoteWorkerEnv && !!active.meta);
  const fullScript = worker?.command || (prelude ? `${prelude}\n\n${active.command}` : active.command);
  return (
    <div>
      <div className="px-4 pt-3 pb-1">
        {statusHeader || (
          <span className="text-[11px] text-[var(--command-fg)]/55 font-mono">
            {configSummary}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between px-4 pt-2 gap-x-3 gap-y-2">
        <CommandTabs tabs={tabs} current={active.id} onSelect={setTab} />
        <div className="flex items-center gap-1.5 shrink-0">
          <CopyButton text={fullScript} onCopy={onCopy} />
          <PopoverButton label="cURL" code={verifyCmd} icon={Terminal} disabled={!active.isRouter} disabledNote={`Clients connect via the ${result.router.label || "Router"} tab — cURL & Bench live there.`} />
          <PopoverButton label="Bench" code={benchCmd} icon={Gauge} disabled={!active.isRouter} disabledNote={`Clients connect via the ${result.router.label || "Router"} tab — cURL & Bench live there.`} />
          {endpointsControls}
        </div>
      </div>
      {isDocker && result.workerDockerSetup && (
        <div className="mx-4 mt-3 rounded-lg border border-[var(--command-fg)]/15 p-3 text-[11px] text-[var(--command-fg)]/70 leading-relaxed">
          <p className="font-semibold">Worker container setup · automatic</p>
          <p className="mt-1">
            Each Prefill / Decode Docker command installs the gRPC servicer inside the vLLM container before starting the worker.
            Installation needs network access and repeats for each new container.
          </p>
          <pre className="mt-2 font-mono whitespace-pre-wrap break-words">{result.workerDockerSetup}</pre>
        </div>
      )}
      {active.isRouter && active.install && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/50 font-mono leading-snug">
          # Install: {active.install}
        </div>
      )}
      {poolWarning && !active.isRouter && (
        <div role="note" className="mx-4 mt-3 rounded-md border border-amber-400/50 bg-amber-400/10 px-3 py-2 text-xs font-medium text-[var(--command-fg)]">
          {poolWarning}
        </div>
      )}
      {active.description && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug">
          # {active.description}
        </div>
      )}
      {layout && (worker || active.isRouter) && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug">
          # {worker ? `${worker.host} · ${worker.id} · ${poolProcessDescription(worker)}` : `Proxy · ${result.router.host}:${result.router.port}`}
          {active.hint && <> · {active.hint}</>}
        </div>
      )}
      {!layout && !active.isRouter && active.meta && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug">
          # {result.sharedNode
            ? `Shared node · ${deviceRange(active.meta.devices)} · ${active.meta.parallelism.toUpperCase()}`
            : active.meta.nodes === 0
            ? `Co-located half-node · ${active.meta.poolGpus} ${deviceUnit} · ${active.meta.parallelism.toUpperCase()}`
            : `${active.meta.nodes} node${active.meta.nodes === 1 ? "" : "s"} × ${(active.meta.poolGpus / Math.max(1, active.meta.nodes))} ${deviceUnit} = ${active.meta.poolGpus} ${deviceUnit} · ${active.meta.parallelism.toUpperCase()}`}
          {!result.sharedNode && active.meta.devices && ` · ${deviceRange(active.meta.devices)} per node`}
          {active.meta.instanceTopology ? ` · ${formatInstanceTopology(active.meta.instanceTopology)}`
            : ` · TP=${active.meta.tp}${active.meta.pp > 1 ? ` · PP=${active.meta.pp}` : ""}${result.prefill.pcp > 1 ? ` · PCP=${active.meta.pcp}` : ""}`}
          {!active.meta.instanceTopology && active.meta.parallelism === "dep" && (active.meta.devices || active.meta.nodes > 1 || result.prefill.pcp > 1) && (
            <> {" · DP="}{active.meta.dpSize}{" (dp_local="}{active.meta.dpLocal}{", one vllm serve per node)"}</>
          )}
        </div>
      )}
      {active.meta?.instanceCount && (
        <label className="px-4 pt-2 flex items-center gap-2 text-[11px] text-[var(--command-fg)]/70">
          Instance
          <select
            aria-label={`${active.label} instance`}
            value={active.meta.currentInstance}
            onChange={(e) => onInstanceChange(active.id, Number(e.target.value))}
            className="rounded border border-[var(--command-fg)]/20 px-1 font-mono bg-[var(--command-bg)]"
          >
            {Array.from({ length: active.meta.instanceCount }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
          </select>
          {active.meta.engineId != null && <span className="font-mono">engine_id {active.meta.engineId}</span>}
        </label>
      )}
      {stageNode && (
        <PoolStepPick label="Host" value={stageNode.host}
          options={active.nodes.map((node) => ({ key: node.host, name: node.host }))}
          onChange={(host) => onRankChange(active.role, active.nodes.find((node) => node.host === host).node_rank)} />
      )}
      {!layout && !active.isRouter && active.meta?.nodes > 1 && onRankChange && (
        <div className="px-4 pt-2 pb-0 flex items-center gap-2 text-[11px] text-[var(--command-fg)]/70 flex-wrap">
          <span className="font-mono uppercase tracking-wider text-[var(--command-fg)]/50">node</span>
          {/* Display node index is 1-based; the emitted rank flag stays 0-based
              to match vLLM's convention — --data-parallel-start-rank for DEP,
              --node-rank for TP. */}
          <input
            type="number"
            min={1}
            max={active.meta.nodes}
            aria-label="Node whose command is shown"
            value={(active.meta.currentNode ?? 0) + 1}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              if (Number.isFinite(n)) onRankChange(active.id, n - 1);
            }}
            className="w-14 px-2 py-0.5 text-xs font-mono tabular-nums rounded border border-[var(--command-fg)]/20 bg-transparent text-[var(--command-fg)] focus:outline-none focus:border-vllm-blue/60"
          />
          {active.meta.instanceTopology ? (
            <>
              <span className="text-[var(--command-fg)]/40">
                of 1..{active.meta.nodes} · DP rank {active.meta.startRank}
              </span>
              <span className="text-[var(--command-fg)]/40 ml-auto">
                {active.meta.structuredLaunch.headless ? "runs --headless" : "serves HTTP"}
              </span>
            </>
          ) : active.meta.parallelism === "dep" ? (
            <>
              <span className="text-[var(--command-fg)]/40">
                of 1..{active.meta.nodes} · start_rank = {active.meta.startRank}
              </span>
              <span className="text-[var(--command-fg)]/40 ml-auto">vLLM spawns {active.meta.dpLocal} local DP ranks per node</span>
            </>
          ) : (
            <>
              <span className="text-[var(--command-fg)]/40">
                of 1..{active.meta.nodes} · --node-rank = {active.meta.currentNode ?? 0}
              </span>
              <span className="text-[var(--command-fg)]/40 ml-auto">
                {(active.meta.currentNode ?? 0) === 0 ? `head node — serves ${result.transport === "grpc" ? "gRPC" : "HTTP"}` : "follower — runs --headless"}
              </span>
            </>
          )}
        </div>
      )}
      {active.id === "pool_container" && (
        <PoolStepPick label="Host" value={containerHost?.host} onChange={setContainerHostId}
          options={containerHosts.map((host) => ({ key: host.host, name: host.host }))}
          hint={`Start one container on each of the ${containerHosts.length} hosts.`} />
      )}
      {["pool_container", "pool_config"].includes(active.id) && layout?.can_create_pool && (
        <PoolStepPick label="Pool" value={layout.pool_mode} onChange={onPoolModeChange}
          options={[{ key: "existing", name: "Use existing pool" }, { key: "new", name: "Prepare new pool" }]} />
      )}
      {active.id === "pool_config" && (
        <PoolStepPick label="File" value={configKey(config)} onChange={setConfigId}
          options={poolConfig.map((step) => ({ key: configKey(step), name: step.label + " · " + step.host }))}
          hint={configView.helper ? "Copy the contents for each file." : "Run each check on its named host."} />
      )}
      {active.id === "pool_service" && (
        <PoolStepPick label="Service" value={service?.id} onChange={setServiceId}
          options={poolService.map((step) => ({ key: step.id, name: step.label + " · " + step.host }))}
          hint="Run inside the container on the named host." />
      )}
      {processes?.length > 1 && (
        <label className="flex items-center gap-2 px-4 pt-2 text-[11px] text-[var(--command-fg)]/70">
          Process
          <select value={worker.id} onChange={(event) => setProcessId(event.target.value)}
            className="rounded border border-[var(--command-fg)]/20 bg-[var(--command-bg)] px-2 py-1 font-mono">
            {processes.map((p) => <option key={p.id} value={p.id}>{p.id}</option>)}
          </select>
          <span>Run each of the {processes.length} processes in its own shell.</span>
        </label>
      )}
      {!layout && !active.isRouter && <CommandNote note={commandNote} />}
      {prelude && (
        <pre className="px-4 pt-3 pb-1 text-[12px] text-[var(--command-fg)]/70 font-mono leading-relaxed whitespace-pre overflow-x-auto">
          <ShellCode>{prelude}</ShellCode>
        </pre>
      )}
      {worker?.preflight_command && <PoolStartupCheck key={worker.id} command={worker.preflight_command}
        hasCheck={!!worker.env.MOONCAKE_CONFIG_PATH || (!!worker.env.MMC_LOCAL_CONFIG_PATH &&
          layout.preflight.some((check) => check.host === worker.host))} />}
      {active.id === "pool_config" && configView.helper ? (
        <>
          <pre className="px-4 py-3 text-[13px] text-[var(--command-fg)] font-mono leading-relaxed whitespace-pre overflow-x-auto">{configView.text}</pre>
          <details key={configKey(config)} className="px-4 pb-3 text-[11px] text-[var(--command-fg)]/70">
            <summary className="cursor-pointer">{configView.helper} (optional)</summary>
            <CopyButton text={config.command} className="mt-2" onCopy={onCopy} />
            <CommandBody command={config.command} />
          </details>
        </>
      ) : <CommandBody command={worker?.launch_command || worker?.command || active.command} />}
      {!!active.waits?.length && (
        <div className="px-4 pb-3 text-[11px] text-[var(--command-fg)]/70 font-mono leading-snug">
          {active.waits.join(" ")}
        </div>
      )}
    </div>
  );
}

function KvStoreLbBlock({ result, verifyCmd, benchCmd, statusHeader, onInstanceChange, installMode, dockerMeta, configSummary, endpointsControls, commandNote, onCopy }) {
  // Tabs in launch order — Mooncake Master · (centralized only) Mooncake
  // Store · vLLM Serve (config heredoc + env + serve — one paste-runnable
  // script per instance node; a Worker tab appears when instances span >1
  // node) · Router last (it needs the backends up, mirroring PD). Only the
  // vLLM command gets docker-wrapped; router / master / store are separate
  // binaries and render as-is with their pip-install hints.
  const [tab, setTab] = useState("config");
  const isDocker = installMode === "docker";
  const wrap = (cmd, env) =>
    isDocker
      ? buildDockerRun({ ...dockerMeta, command: cmd, env, hostNetwork: !!result.instanceTopology && result.nodeCount > 1 })
      : cmd;

  const instances = result.instances || 2;
  const nodesPer = result.nodeCount || 1;
  // All config-file writing is centralized on ONE "Mooncake Config" tab
  // (launch step 0): it exports both path vars with sane defaults, then
  // writes the files via UNQUOTED heredocs — any $VAR left unfilled resolves
  // from the paster's shell, and unset vars expand to "" (exactly the
  // auto-select default for $MOONCAKE_DEVICE_NAME). Every other tab just
  // references the files through the env vars instead of repeating heredocs.
  // Sizing/NIC notes from the YAML render as leading # lines.
  const configsCommand = buildMooncakeConfigsCommand(
    result.mooncakeConfig, result.mooncakeConfigNote, result.store,
  );

  const requires = result.vllm.install ? ` Requires: ${result.vllm.install}` : "";
  const currentInstance = result.currentInstance ?? 0;
  // Node-tab naming matches MultiNodeBlock / PD ("Head" / "Node 1") so
  // multi-node reads the same everywhere; single-node instances keep the
  // plain "vLLM Serve" tab. Router (absent at 1 instance) stays last.
  const tabs = [
    {
      id: "config", label: "Mooncake Config", command: configsCommand, env: {},
      description: `Run once on every node (instances${result.store ? " + store node" : ""}) before the steps to the right — they read these files via $MOONCAKE_CONFIG_PATH${result.store ? " / $MOONCAKE_STORE_CONFIG_PATH" : ""}.`,
    },
    { id: "master", label: "Mooncake Master", command: result.master.command, env: {}, description: result.master.description },
    ...(result.store ? [{ id: "store", label: "Mooncake Store", command: result.store.command, env: {}, description: result.store.description }] : []),
    {
      id: "vllm", label: nodesPer > 1 ? "Head" : "vLLM Serve", isVllm: true,
      command: wrap(result.vllm.command, result.vllm.env), env: result.vllm.env,
      description: nodesPer > 1
        ? `Head node of each instance (each instance spans ${nodesPer} nodes).${requires}`
        : instances > 1
          ? `One per instance node.${requires}`
          : `Single instance — clients connect to it directly.${requires}`,
    },
    // One tab per follower node of an instance — each rank is a distinct
    // command (--node-rank / --data-parallel-start-rank), never a repeat.
    ...(result.vllm.workerCommands
      || (result.vllm.workerCommand ? [result.vllm.workerCommand] : [])
    ).map((cmd, i) => ({
      id: `vllm_worker${i + 1}`, label: `Node ${i + 1}`, isVllm: true,
      command: wrap(cmd, result.vllm.env), env: result.vllm.env,
      description: `Follower node ${i + 1} of ${nodesPer - 1} in each instance (rank ${i + 1}, --headless).`,
    })),
    ...(result.router ? [{ id: "router", label: "Router", command: result.router.command, env: {}, description: `LB across ${instances} vLLM instances. Install: ${result.router.install}` }] : []),
  ].map((t, i) => ({ ...t, step: i + 1 }));
  const active = tabs.find((t) => t.id === tab) || tabs[0];
  const prelude = isDocker ? "" : envToExports(active.env);
  const fullScript = prelude ? `${prelude}\n\n${active.command}` : active.command;
  // cURL/Bench live where clients connect: the router tab, or the vLLM tab
  // when a single instance serves directly. On other tabs they render
  // disabled (not hidden) so the reader learns where they went.
  const clientTabId = result.router ? "router" : "vllm";
  // Must match the vLLM tab's actual label — it reads "Head" when each
  // instance spans multiple nodes.
  const clientTabLabel = result.router ? "Router" : nodesPer > 1 ? "Head" : "vLLM Serve";
  const isClientTab = active.id === clientTabId;

  return (
    <div>
      <div className="px-4 pt-3 pb-1">
        {statusHeader || (
          <span className="text-[11px] text-[var(--command-fg)]/55 font-mono">
            {configSummary}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between px-4 pt-2 gap-x-3 gap-y-2">
        <CommandTabs tabs={tabs} current={active.id} onSelect={setTab} />
        <div className="flex items-center gap-1.5 shrink-0">
          <CopyButton text={fullScript} onCopy={onCopy} />
          <PopoverButton label="cURL" code={verifyCmd} icon={Terminal} disabled={!isClientTab} disabledNote={`Clients connect via the ${clientTabLabel} tab — cURL & Bench live there.`} />
          <PopoverButton label="Bench" code={benchCmd} icon={Gauge} disabled={!isClientTab} disabledNote={`Clients connect via the ${clientTabLabel} tab — cURL & Bench live there.`} />
          {endpointsControls}
        </div>
      </div>
      {active.description && (
        <div className="px-4 pt-3 text-[11px] text-[var(--command-fg)]/55 font-mono leading-snug">
          # {active.description}
        </div>
      )}
      {active.isVllm && instances > 1 && onInstanceChange && (
        <div className="px-4 pt-2 pb-0 flex items-center gap-2 text-[11px] text-[var(--command-fg)]/70 flex-wrap">
          <span className="font-mono uppercase tracking-wider text-[var(--command-fg)]/50">instance</span>
          {/* Display index is 1-based to match the router's $VLLM_INSTANCE_N. */}
          <input
            type="number"
            min={1}
            max={instances}
            aria-label="Instance whose command is shown"
            value={currentInstance + 1}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              if (Number.isFinite(n)) onInstanceChange(n - 1);
            }}
            className="w-14 px-2 py-0.5 text-xs font-mono tabular-nums rounded border border-[var(--command-fg)]/20 bg-transparent text-[var(--command-fg)] focus:outline-none focus:border-vllm-blue/60"
          />
          <span className="text-[var(--command-fg)]/40">
            of 1..{instances} — runs on $VLLM_INSTANCE_{currentInstance + 1}
          </span>
        </div>
      )}
      {active.isVllm && <CommandNote note={commandNote} />}
      {prelude && (
        <pre className="px-4 pt-3 pb-1 text-[12px] text-[var(--command-fg)]/70 font-mono leading-relaxed whitespace-pre overflow-x-auto">
          <ShellCode>{prelude}</ShellCode>
        </pre>
      )}
      <CommandBody command={active.command} />
    </div>
  );
}
