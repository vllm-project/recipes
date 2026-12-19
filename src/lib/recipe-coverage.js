// Which hardware a recipe covers, when that is narrower than the model.
//
// A recipe's variants may list `supported_hardware`: the hardware its author
// qualified. When every variant's list leaves out a whole brand (a recipe
// written for Xeon, TPU or Ascend), the builder greys that brand's pills, which
// reads as "this model doesn't run on NVIDIA" when the recipe only doesn't say:
// nobody may have tried, or it may not run. Confirmed blockers are marked
// `meta.hardware: unsupported`; an allowlist gap is unknown, and the note says
// only that. An overlay source (vllm-ascend) that owns a
// whole recipe is the common case: it may only cover its granted brands
// (scripts/assemble-content.mjs). The page, the builder's hardware pills, the
// JSON API and the Markdown say so.
//
// Only allowlists count: hardware a variant's precision can't run on (NVFP4 on
// AMD) or that `meta.hardware` marks `unsupported` is a real limit, not a gap.

import { isHardwareSupported, isPrecisionCompatible, isVariantHardwareSupported, pickFittingVariant } from "./command-synthesis.js";

export const CORE_RECIPES_URL = "https://github.com/vllm-project/vllm/tree/main/recipes";

function shownProfiles(recipe, taxonomy) {
  return Object.entries(taxonomy?.hardware_profiles || {})
    .filter(([id, p]) => !p.restricted || id in (recipe.meta?.hardware || {}));
}

/**
 * Whether a hardware pill is greyed only because no variant lists it in
 * `supported_hardware`: some variant's precision runs there and the recipe
 * doesn't mark it unsupported, but no variant runs there.
 */
export function isUncoveredHardware(recipe, profile, hwId) {
  if (!profile || !isHardwareSupported(recipe, hwId)) return false;
  if (pickFittingVariant(recipe, profile, hwId)) return false;
  return Object.values(recipe.variants || {}).some((v) =>
    isPrecisionCompatible(profile, v) && !isVariantHardwareSupported(v, hwId, profile));
}

/**
 * `{ brands, missing_brands, owner, contribute_url }`
 * when a whole brand's hardware is uncovered (see isUncoveredHardware), else
 * null. `brands` are the brands some variant runs on; `owner` is the repo that
 * maintains the recipe; `contribute_url` is where a recipe for the missing
 * hardware goes: the recipe file itself when vllm core owns it, else vllm's
 * recipes directory (a vllm-ascend recipe can't add NVIDIA content).
 */
export function recipeCoverage(recipe, taxonomy) {
  if (!recipe?.hf_id || (recipe.meta?.tasks || []).includes("omni")) return null;
  const byBrand = new Map();
  for (const [id, p] of shownProfiles(recipe, taxonomy)) {
    if (!p.brand) continue;
    const e = byBrand.get(p.brand) || { runs: false, uncovered: false };
    if (isHardwareSupported(recipe, id) && pickFittingVariant(recipe, p, id)) e.runs = true;
    else if (isUncoveredHardware(recipe, p, id)) e.uncovered = true;
    byBrand.set(p.brand, e);
  }
  const brands = [...byBrand].filter(([, e]) => e.runs).map(([b]) => b);
  const missing = [...byBrand].filter(([, e]) => !e.runs && e.uncovered).map(([b]) => b);
  if (brands.length === 0 || missing.length === 0) return null;
  const src = recipe.source || {};
  const overlayOwned = src.role === "overlay";
  return {
    brands,
    missing_brands: missing,
    owner: src.repo || null,
    contribute_url: (!overlayOwned && src.edit_url) || CORE_RECIPES_URL,
  };
}

/** "Huawei", "Intel and Huawei", "Intel, Google and Huawei". */
export function brandsLabel(brands = []) {
  return brands.length <= 1 ? (brands[0] || "") : `${brands.slice(0, -1).join(", ")} and ${brands[brands.length - 1]}`;
}

/** Why a pill for uncovered hardware is disabled. */
export function uncoveredHardwareReason(recipe, profile) {
  const name = profile?.display_name || "this hardware";
  return `Not covered by this recipe: it has no ${name} configuration, so whether ${name} works isn't known here, either way.`;
}

/**
 * `{ brands, variants, source, owner, contribute_url }`
 * when the assembler gave an overlay-owned recipe generic variants for other
 * hardware (src/lib/derive-hardware.js), else null. `variants` maps each
 * generic variant to the one it was derived from.
 */
export function recipeDerivation(recipe) {
  const d = recipe?.source?.derived;
  if (!d?.variants || Object.keys(d.variants).length === 0) return null;
  return {
    brands: d.brands || [],
    variants: d.variants,
    source: recipe.source.source,
    owner: recipe.source.repo || null,
    contribute_url: CORE_RECIPES_URL,
  };
}

/**
 * How the Variant row shows `key`: `{ label, description }`. A generic variant
 * and its source serve one checkpoint and show as one pill, so both read the
 * same on every hardware: the precision, and the generic variant's
 * description, which covers both. A source label such as "BF16 (Ascend)" or a
 * description such as "… on Ascend" only fits the platform's hardware.
 */
export function variantDisplay(recipe, key) {
  const v = recipe?.variants?.[key] || {};
  const pairs = recipeDerivation(recipe)?.variants || {};
  const gen = key in pairs ? key : Object.keys(pairs).find((g) => pairs[g] === key);
  const g = gen && recipe.variants?.[gen];
  if (!g || !recipe.variants?.[pairs[gen]]) return { label: v.label || v.precision, description: v.description };
  return { label: v.precision, description: g.description };
}

/**
 * Variant keys the Variant row hides: a generic variant and its source serve
 * the same checkpoint and read alike, so only the one that runs on the
 * selected hardware is shown (`runsHere(variant)`); the source otherwise.
 */
export function hiddenTwinVariants(recipe, runsHere) {
  const hidden = new Set();
  for (const [gen, src] of Object.entries(recipeDerivation(recipe)?.variants || {})) {
    const g = recipe.variants?.[gen];
    if (!g || !recipe.variants?.[src]) continue;
    hidden.add(runsHere(g) ? src : gen);
  }
  return hidden;
}

/** What a rendering of `variantKey` says about being derived, or null. */
export function derivedVariantInfo(recipe, variantKey) {
  const d = recipeDerivation(recipe);
  const from = d?.variants[variantKey];
  return from ? { from_variant: from, source: d.source, owner: d.owner, verified: false } : null;
}
