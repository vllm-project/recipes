// Generic variants for recipes an overlay source owns.
//
// vllm-ascend may own a whole recipe for a model vLLM has none for yet, and
// such a recipe covers only Ascend. Every model vLLM Ascend runs is one vLLM
// runs elsewhere too, so the assembler gives each variant that serves the
// page's own checkpoint a generic sibling for the other brands: the same
// checkpoint, the variant's model-level args, and vLLM's defaults for
// everything platform-specific — no environment, no pinned image, the stock
// install. It's derived, not verified, and says so.
//
// The sibling is purely additive: the original variants, and so every Ascend
// rendering, stay as they were. `derivationChanges` proves that on every
// build by rendering the in-scope hardware before and after; the assembler
// keeps the original recipe when anything differs.

import { AscendMountConflictError } from "./ascend-docker.js";
import { computeDockerMeta, defaultDockerImages } from "./command-synthesis.js";
import { buildVariantRendering, resolveSelection, synthesizeInstall } from "./recipe-render.js";
import { brandsLabel } from "./recipe-coverage.js";

const SINGLE_NODE = /^single_node_/;

function uniqueKey(variants, base) {
  let key = base;
  for (let i = 2; key in variants; i++) key = `${base}_${i}`;
  return key;
}

/**
 * `{ recipe, derived: { brands, variants: { <generic key>: <source key> } } }`
 * for a recipe owned by an overlay source whose scope is `brands`, or null
 * when no variant serves `hfId` or no other brand's hardware exists.
 */
export function deriveGenericVariants(recipe, hfId, { brands, source, taxonomy }) {
  const profiles = taxonomy?.hardware_profiles || {};
  const scope = new Set(brands || []);
  // The author knows the model needs the platform (say, a model only the
  // platform plugin implements): no generic variants.
  if (recipe?.meta?.generic_variants === false) return null;
  // Omni models are served by vLLM-Omni, a separate package the platform's own
  // install brings: the stock install a generic variant gets can't run `--omni`.
  if (recipe?.meta?.tasks?.includes("omni")) return null;
  if (!scope.size || !recipe?.variants || recipe.model?.model_id !== hfId) return null;
  // Hardware shown by default and not gated on an explicit variant opt-in
  // (restricted profiles still need `meta.hardware`; HCU needs its own image).
  // A brand-keyed model image pin names the platform's image for that brand;
  // a variant can only override the NVIDIA one (a string), so other brands it
  // names get no generic variant.
  const pin = recipe.model?.docker_image;
  const pinnedBrands = pin && typeof pin === "object"
    ? ["amd", "tpu", "intel"].filter((b) => typeof pin[b] === "string")
    : [];
  const other = Object.entries(profiles)
    .filter(([, p]) => p.brand && !scope.has(p.brand) && !p.restricted && !p.requires_variant_opt_in)
    .filter(([, p]) => !pinnedBrands.includes(p.brand.toLowerCase()));
  // A variant serving the page's own checkpoint, whose args don't name a file
  // on the platform's own image (an absolute path, such as a chat template).
  const modelArgs = (v) => [...(v.base_args ?? recipe.model?.base_args ?? []), ...(v.extra_args || [])];
  const eligible = Object.entries(recipe.variants)
    .filter(([, v]) => (v?.model_id ?? hfId) === hfId)
    .filter(([, v]) => !modelArgs(v).some((a) => typeof a === "string" && /^\//.test(a)));
  if (!other.length || !eligible.length) return null;

  const out = structuredClone(recipe);
  const envKeys = Object.keys(recipe.model?.base_env || {});
  const derived = {};
  const generic = [];
  const otherBrands = [...new Set(other.map(([, p]) => p.brand))];
  for (const [key, v] of eligible) {
    const genKey = uniqueKey(out.variants, `${key}_generic`);
    const precision = String(v.precision || "").toUpperCase();
    // No label: the pill reads as the precision. The builder shows one pill
    // per checkpoint (hiddenTwinVariants), so it never sits beside its source.
    const gen = {
      precision: v.precision,
      vram_minimum_gb: v.vram_minimum_gb,
      // Shown for the source too (variantDisplay), so it covers both.
      description: `${precision} weights. On ${brandsLabel(brands)} hardware this runs the ${source || "platform"} recipe's configuration; on ${brandsLabel(otherBrands)} it runs with vLLM's defaults, derived from that recipe and not verified there.`,
      supported_hardware: other.map(([id]) => id),
    };
    // The checkpoint's own settings carry over; platform tuning (env, image,
    // install, hardware overrides, hub) does not.
    for (const k of ["tp", "base_args", "extra_args", "min_vllm_version", "nightly_required", "supported_features", "supported_frontends", "default_modes", "precision_hardware"]) {
      if (v[k] !== undefined) gen[k] = structuredClone(v[k]);
    }
    gen.install = { pip: {}, docker: {} };
    if (envKeys.length) gen.remove_env = envKeys;
    // A string pin, or a brand-keyed one with an NVIDIA entry, sets NVIDIA's
    // image: restore vLLM's.
    if (typeof pin === "string" || (pin && typeof pin === "object" && ("nvidia" in pin || "cu129" in pin || "cu130" in pin))) {
      gen.docker_image = defaultDockerImages(gen.nightly_required === true || recipe.model?.nightly_required === true).nvidia;
    }
    generic.push([genKey, gen]);
    derived[genKey] = key;
  }
  // Generic variants lead: on NVIDIA/AMD they are what the reader picks from.
  out.variants = { ...Object.fromEntries(generic), ...out.variants };

  // Unbranded install steps were written for the platform.
  if (Array.isArray(out.dependencies)) {
    const brand = brands.length === 1 ? brands[0] : [...brands];
    out.dependencies = out.dependencies.map((d) => (d && d.brand === undefined ? { ...d, brand } : d));
  }

  // Multi-node and PD layouts were tuned for the platform's nodes: the
  // generic variants serve single-node strategies only.
  const otherBrandKeys = [...new Set(other.map(([, p]) => p.brand.toLowerCase()))];
  for (const s of recipe.compatible_strategies || []) {
    if (SINGLE_NODE.test(s)) continue;
    out.strategy_hardware ??= {};
    out.strategy_hardware[s] ??= {};
    for (const b of otherBrandKeys) out.strategy_hardware[s][b] ??= "unsupported";
  }

  return { recipe: out, derived: { brands: [...new Set(other.map(([, p]) => p.brand))], variants: derived } };
}

// An install block as a reader on `profile` sees it: the extra steps whose
// `brand` matches, without the field (branding the platform's unbranded steps
// changes what other hardware shows, not this one).
function installAsShown(install, profile) {
  if (!install?.extras) return install;
  const extras = install.extras
    .filter((d) => !d?.brand || [].concat(d.brand).includes(profile.brand))
    .map(({ brand: _brand, ...d }) => d);
  return { ...install, extras };
}

/**
 * Differences between two recipes' renderings on the hardware of `brands`:
 * every variant on every shown profile, its install block, the page default
 * for that hardware, and every preset point there. Empty means the derived
 * recipe renders the platform exactly as the original does.
 */
export function derivationChanges(before, after, hfId, { brands, taxonomy, strategies }) {
  const profiles = taxonomy?.hardware_profiles || {};
  const scope = new Set(brands || []);
  const declared = before.meta?.hardware || {};
  const a = { ...before, hf_id: hfId };
  const b = { ...after, hf_id: hfId };
  const changes = [];
  const same = (label, f) => {
    const serialize = (recipe) => {
      try {
        return JSON.stringify(f(recipe));
      } catch (e) {
        if (e instanceof AscendMountConflictError)
          throw new AscendMountConflictError(`${hfId} (${label}): ${e.message}`, { cause: e });
        return `error: ${e.message}`;
      }
    };
    if (serialize(a) !== serialize(b)) changes.push(label);
  };
  for (const [id, p] of Object.entries(profiles)) {
    if (!scope.has(p.brand) || (p.restricted && !(id in declared))) continue;
    for (const k of Object.keys(before.variants || {})) {
      same(`${id} × ${k}`, (r) => buildVariantRendering(r, k, id, strategies, taxonomy));
      same(`${id} × ${k} install`, (r) => installAsShown(synthesizeInstall(r, r.variants[k], computeDockerMeta(r, r.variants[k], p, id, taxonomy)), p));
    }
    same(`${id} default`, (r) => {
      const s = resolveSelection(r, new URLSearchParams({ hardware: id }), strategies, taxonomy);
      return [s.rendering, s.selection];
    });
    for (const [pk, preset] of Object.entries(before.presets || {})) {
      if (preset?.hardware !== id) continue;
      for (const pt of [null, ...Object.keys(preset.points || {})]) {
        const q = new URLSearchParams({ hardware: id, preset: pk, ...(pt && { point: pt }) });
        same(`${id} preset ${pk}${pt ? `@${pt}` : ""}`, (r) => resolveSelection(r, q, strategies, taxonomy).rendering);
      }
    }
  }
  return changes;
}
