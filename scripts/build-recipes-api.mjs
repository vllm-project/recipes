/**
 * Build-time script: reads YAML recipe/strategy/taxonomy files,
 * writes static JSON files for the API.
 *
 * API URLs (friendly, no /api/ prefix):
 *   /models.json                                — all recipes index
 *   /{hf_id}.json                               — single recipe (default-hw rendering)
 *   /{hf_id}/strategies/{strategy}.json         — default-hw alternative (per strategy)
 *   /{hf_id}/hw/{hw}.json                       — per-hardware rendering
 *   /{hf_id}/hw/{hw}/strategies/{strategy}.json — per-(hw, strategy) alternative
 *   /{hf_id}/presets/{preset}.json              — a tuned preset, one rendering per point
 *   /strategies.json                            — all strategies
 *   /strategies/{strategy}.json                 — single strategy spec
 *   /taxonomy.json                              — controlled vocabulary
 *   /quickstart/8x-h100.json                    — hardware quickstart
 *
 * Rendered on demand, not written here (src/app/api/render/):
 *   /{hf_id}.md?{page query}                    — a page URL's configuration as Markdown
 *   /{hf_id}.json?{page query}                  — the same as one JSON rendering
 *
 * Run: node scripts/build-recipes-api.mjs
 */

import fs from "fs";
import path from "path";
import yaml from "js-yaml";
import Ajv from "ajv";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { BASELINE, effectivePreset, presetImage, presetPoints, presetSelect, resolvePresetKey, validatePresets, withPreset } from "../src/lib/recipe-presets.js";
import { hasExternalModelReference, hasManualModelScopeEnv } from "../src/lib/checkpoint-link.js";
import { CONTEXT_KINDS, validateContextEntries } from "../src/lib/recipe-context.js";
import { missingGuideSections } from "../src/lib/recipe-lint.js";
import {
  pickDefaultHardware,
  pickLinkedSelection,
  listCompatibleHardware,
  fitsSingleNode,
  isHardwareScalable,
  isKvStoreBrandSupported,
  isVariantHardwareSupported,
  variantRunsOnHardware,
  variantIncompatibleReason,
  strategyAllowsKvOffload,
  presetVariantKey,
  pdFitsSingleNode,
  pdRoleNodes,
  pdRoleParallelism,
  resolveCommand,
  computeDockerMeta,
  buildDockerRun,
  buildDockerArgv,
  nodesForStrategy,
  isStrategyReachable,
  isStrategySupportedOnHardware,
  effectiveCompatibleStrategies,
  isFeatureAllowedForVariant,
  isFrontendSupported,
  resolveFrontend,
  versionBelow,
  FALLBACK_FRONTEND,
  kvOffloadOptionErrors,
  hardwareKeyedValue,
  variantUnavailableReason,
} from "../src/lib/command-synthesis.js";
import { contentChannel, contentDir, loadProvenance } from "../src/lib/content-root.js";
import { pickCheckpointVariant } from "../src/lib/recipes.js";
import { buildVariantRendering, defaultFeaturesFor, pickPdNodes, renderCommand, resolveSelection, synthesizeInstall } from "../src/lib/recipe-render.js";
import { assembleChannel } from "./assemble-content.mjs";
import { recipeCoverage } from "../src/lib/recipe-coverage.js";
import { loadOverrides } from "./lib/content-sources.mjs";

const ROOT = process.cwd();
// RECIPES_PUBLIC_DIR redirects the output (validate-source.mjs builds into a
// temp dir so a check never clobbers the dev site's public/).
const PUBLIC = process.env.RECIPES_PUBLIC_DIR ? path.resolve(process.env.RECIPES_PUBLIC_DIR) : path.join(ROOT, "public");

// Assemble the channel's sources into .content/<channel>/ first (cheap and
// local — remote sources must already be fetched by sync-sources.mjs), so a
// new or edited YAML in any source is picked up. RECIPES_CONTENT_DIR points at
// a prebuilt tree instead.
if (!process.env.RECIPES_CONTENT_DIR) {
  assembleChannel(contentChannel(), { overrides: loadOverrides() });
}
const CONTENT = contentDir();
const provenance = loadProvenance();

// Report a recipe by the path in its source repo, not its .content/ alias.
function sourceRel(file) {
  const hfId = path.relative(path.join(CONTENT, "models"), file).replace(/\.(yaml|yml)$/, "").split(path.sep).join("/");
  const p = provenance[hfId];
  return p ? (p.repo ? `${p.repo}:${p.path}` : p.path) : path.relative(ROOT, file);
}

function readYaml(filePath) {
  return yaml.load(fs.readFileSync(filePath, "utf8"), { filename: path.relative(ROOT, filePath) });
}

function writeJson(relPath, data) {
  const fullPath = path.join(PUBLIC, relPath);
  fs.mkdirSync(path.dirname(fullPath), { recursive: true });
  fs.writeFileSync(fullPath, JSON.stringify(data, null, 2));
}

// Normalize dates (js-yaml parses YYYY-MM-DD as Date objects)
function normalizeDates(obj) {
  if (obj instanceof Date) return obj.toISOString().split("T")[0];
  if (Array.isArray(obj)) return obj.map(normalizeDates);
  if (obj && typeof obj === "object") {
    return Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, normalizeDates(v)]));
  }
  return obj;
}


// Validate the feature/mode cross-references before synthesis. Modes are
// intentionally a strict alternative to a feature's flat `args`: accepting
// both makes one silently shadow the other. Every checkpoint must retain at
// least one usable mode so enabling the parent feature can never be a no-op.
function validateFeatureModes(recipe, sourceFile) {
  const errors = [];
  const features = recipe.features || {};
  const variants = recipe.variants || {};

  for (const [featureKey, feature] of Object.entries(features)) {
    if (feature?.modes === undefined) continue;
    const modes = feature.modes;
    const modeKeys = modes && typeof modes === "object" && !Array.isArray(modes)
      ? Object.keys(modes)
      : [];

    if (modeKeys.length === 0) {
      errors.push(`features.${featureKey}.modes must be a non-empty map`);
      continue;
    }
    if (feature.args !== undefined) {
      errors.push(`features.${featureKey} cannot declare both args and modes`);
    }
    if (feature.default_mode && !modeKeys.includes(feature.default_mode)) {
      errors.push(`features.${featureKey}.default_mode references unknown mode ${feature.default_mode}`);
    }

    for (const [modeKey, mode] of Object.entries(modes)) {
      if (!Array.isArray(mode?.args)) {
        errors.push(`features.${featureKey}.modes.${modeKey}.args must be an array`);
      }
      if (mode?.variants !== undefined && !Array.isArray(mode.variants)) {
        errors.push(`features.${featureKey}.modes.${modeKey}.variants must be an array`);
      }
      const modeVariants = Array.isArray(mode?.variants) ? mode.variants : [];
      for (const variantKey of modeVariants) {
        if (!Object.hasOwn(variants, variantKey)) {
          errors.push(`features.${featureKey}.modes.${modeKey}.variants references unknown variant ${variantKey}`);
        }
      }
    }

    for (const variantKey of Object.keys(variants)) {
      if (!isFeatureAllowedForVariant(variants[variantKey], featureKey)) continue;
      const available = modeKeys.some((modeKey) => {
        const allow = modes[modeKey]?.variants;
        return !Array.isArray(allow) || allow.length === 0 || allow.includes(variantKey);
      });
      if (!available) {
        errors.push(`features.${featureKey} has no mode available for variant ${variantKey}`);
      }
    }
  }

  for (const [variantKey, variant] of Object.entries(variants)) {
    for (const featureKey of variant.supported_features || []) {
      if (!Object.hasOwn(features, featureKey)) {
        errors.push(`variants.${variantKey}.supported_features: unknown feature "${featureKey}"`);
      }
    }
    for (const [featureKey, modeKey] of Object.entries(variant?.default_modes || {})) {
      const feature = features[featureKey];
      const mode = feature?.modes?.[modeKey];
      if (!feature) {
        errors.push(`variants.${variantKey}.default_modes references unknown feature ${featureKey}`);
      } else if (!feature.modes) {
        errors.push(`variants.${variantKey}.default_modes references non-modal feature ${featureKey}`);
      } else if (!mode) {
        errors.push(`variants.${variantKey}.default_modes.${featureKey} references unknown mode ${modeKey}`);
      } else if (Array.isArray(mode.variants) && mode.variants.length > 0 && !mode.variants.includes(variantKey)) {
        errors.push(`variants.${variantKey}.default_modes.${featureKey} selects mode ${modeKey}, which is unavailable for that variant`);
      } else if (!isFeatureAllowedForVariant(variant, featureKey)) {
        errors.push(`variants.${variantKey}.default_modes.${featureKey}: feature is excluded by supported_features`);
      }
    }
  }

  if (errors.length) {
    const rel = sourceRel(sourceFile);
    throw new Error(`Invalid feature modes in ${rel}:\n  - ${errors.join("\n  - ")}`);
  }
}

// Frontend keys under `model` are matched by exact id against
// `taxonomy.frontends`, so a typo would silently keep a broken frontend
// selectable (or default to one that doesn't exist). `default_frontend` must
// name a known frontend; `<id>_frontend` may only opt a non-baseline frontend
// out (`unsupported`), and never the one the recipe defaults to.
function validateFrontends(recipe, sourceFile, taxonomy) {
  const errors = [];
  const known = taxonomy.frontends || {};
  const model = recipe.model || {};
  const def = model.default_frontend;
  if (def !== undefined && !known[def]) {
    errors.push(`model.default_frontend: unknown frontend "${def}" (known: ${Object.keys(known).join(", ")})`);
  }
  for (const [key, value] of Object.entries(model)) {
    const m = key.match(/^(.+)_frontend$/);
    if (!m || key === "default_frontend") continue;
    const id = m[1];
    if (!known[id]) {
      errors.push(`model.${key}: unknown frontend "${id}" (known: ${Object.keys(known).join(", ")})`);
    } else if (id === FALLBACK_FRONTEND) {
      errors.push(`model.${key}: the ${id} frontend is the fallback and can't be marked unsupported`);
    } else if (value !== "unsupported") {
      errors.push(`model.${key} must be "unsupported" (omit the key when the frontend works)`);
    } else if (def === id) {
      errors.push(`model.default_frontend is "${id}", but model.${key} marks it unsupported`);
    }
  }
  for (const [key, variant] of Object.entries(recipe.variants || {})) {
    for (const id of variant.supported_frontends || []) {
      if (!isFrontendSupported(recipe, id)) {
        errors.push(`variants.${key}.supported_frontends: "${id}" is unsupported by this recipe`);
      }
    }
  }
  if (errors.length) {
    const rel = sourceRel(sourceFile);
    throw new Error(`Invalid frontend config in ${rel}:\n  - ${errors.join("\n  - ")}`);
  }
}

// Validate every hardware-keyed map against the taxonomy vocabulary. Hardware
// lookups are exact string matches (`isHardwareSupported`, `hardwareKeyedValue`),
// so a key naming no known GPU is silently inert: an author's `verified` badge
// never renders, and — worse — an intended `unsupported` opt-out never disables
// anything. Nothing downstream can detect that, hence the build-time check.
//
// Three keyspaces, matching the schema in CLAUDE.md:
//   - exact:   only a taxonomy profile id (`meta.hardware`)
//   - variant selectors: profile id or `arch:<compute_arch>`
//   - layered: profile id > generation > brand > `default` (`strategy_hardware`,
//              variant `tp`, `hardware_overrides`)
function validateHardwareKeys(recipe, sourceFile, taxonomy, strategies) {
  const errors = [];
  const profiles = taxonomy?.hardware_profiles || {};
  const ids = new Set(Object.keys(profiles));
  const generations = new Set();
  const brands = new Set();
  const computeArchs = new Set();
  for (const p of Object.values(profiles)) {
    if (p?.generation) generations.add(p.generation);
    if (p?.brand) brands.add(String(p.brand).toLowerCase());
    if (p?.compute_arch) computeArchs.add(p.compute_arch);
  }
  const layered = new Set([...ids, ...generations, ...brands, "default"]);

  // Hardware no wheel runs on (a profile's `install.pip: false`) is only reachable
  // through the image, so a recipe declaring it can't also turn Docker off.
  if (recipe.model?.install?.docker === false) {
    for (const [id, state] of Object.entries(recipe.meta?.hardware || {})) {
      if (state !== "unsupported" && profiles[id]?.install?.pip === false) {
        errors.push(`meta.hardware.${id}: this hardware is Docker-only, but model.install.docker is false`);
      }
    }
  }

  const exact = (loc, key) => {
    if (!ids.has(key)) errors.push(`${loc} references unknown hardware profile ${key}`);
  };
  const keyed = (loc, key) => {
    if (!layered.has(key)) errors.push(`${loc} references unknown hardware key ${key}`);
  };
  const keysOf = (o) => (o && typeof o === "object" && !Array.isArray(o) ? Object.keys(o) : []);

  if (recipe?.meta?.default_hardware) exact("meta.default_hardware", recipe.meta.default_hardware);
  for (const k of keysOf(recipe?.meta?.hardware)) exact("meta.hardware", k);

  for (const [kvId, map] of Object.entries(recipe?.kv_cache_strategy_hardware || {})) {
    for (const k of keysOf(map)) exact(`kv_cache_strategy_hardware.${kvId}`, k);
  }

  for (const [sId, map] of Object.entries(recipe?.strategy_hardware || {})) {
    for (const k of keysOf(map)) keyed(`strategy_hardware.${sId}`, k);
  }

  for (const k of keysOf(recipe?.hardware_overrides)) keyed("hardware_overrides", k);

  // PD pools: `nodes` / `parallelism` / `tp` take a hardware-keyed map too.
  for (const role of ["prefill", "decode"]) {
    const cfg = recipe?.strategy_overrides?.pd_cluster?.[role];
    for (const field of ["nodes", "parallelism", "tp"]) {
      for (const k of keysOf(cfg?.[field])) keyed(`strategy_overrides.pd_cluster.${role}.${field}`, k);
    }
  }

  // `strategy_min_gpus` mixes strategy ids with an exact-GPU-id keyspace; only
  // the latter is ours to check.
  for (const k of keysOf(recipe?.strategy_min_gpus)) {
    if (!strategies?.[k]) exact("strategy_min_gpus", k);
  }

  for (const [variantKey, variant] of Object.entries(recipe?.variants || {})) {
    const at = `variants.${variantKey}`;
    for (const k of variant?.supported_hardware || []) {
      if (k.startsWith("arch:")) {
        if (!computeArchs.has(k.slice(5))) errors.push(`${at}.supported_hardware references unknown compute architecture ${k}`);
      } else {
        exact(`${at}.supported_hardware`, k);
      }
    }
    for (const k of keysOf(variant?.hardware_overrides)) keyed(`${at}.hardware_overrides`, k);
    if (variant?.tp && typeof variant.tp === "object") {
      for (const k of keysOf(variant.tp)) keyed(`${at}.tp`, k);
    }
    // `precision_hardware` widens a precision's hardware constraint by value,
    // not by key — check the vocabulary it names.
    const ph = variant?.precision_hardware;
    if (ph?.generation && !generations.has(ph.generation)) {
      errors.push(`${at}.precision_hardware.generation references unknown generation ${ph.generation}`);
    }
    if (ph?.brand && !brands.has(String(ph.brand).toLowerCase())) {
      errors.push(`${at}.precision_hardware.brand references unknown brand ${ph.brand}`);
    }
  }

  for (const [featureKey, feature] of Object.entries(recipe?.features || {})) {
    for (const k of keysOf(feature?.hardware_overrides)) keyed(`features.${featureKey}.hardware_overrides`, k);
    for (const [modeKey, mode] of Object.entries(feature?.modes || {})) {
      const at = `features.${featureKey}.modes.${modeKey}`;
      for (const k of keysOf(mode?.hardware)) keyed(`${at}.hardware`, k);
      for (const k of keysOf(mode?.hardware_overrides)) keyed(`${at}.hardware_overrides`, k);
    }
  }

  if (errors.length) {
    const rel = sourceRel(sourceFile);
    throw new Error(`Invalid hardware keys in ${rel}:\n  - ${errors.join("\n  - ")}`);
  }
}

// Validate the reference fields that name another object — a feature, a
// variant, a platform, a strategy. Each one is a plain lookup that misses
// silently, and each miss changes the rendered page with nothing to notice:
//
//   meta.platforms                → no Deploy option at all: resolveRecipePlatforms
//                                   drops an entry the catalog has no id for
//   opt_in_features               → the feature stays ON, the opposite of what
//                                   the author asked
//   hardware_opt_in_features.<hw> → same, for one GPU
//   meta.default_variant.<hw>     → pickFittingVariant ignores the pick and
//                                   substitutes the largest-footprint fit
//   default_strategy              → recommendStrategy ignores it and opens on
//                                   the TP-first heuristic
//
// None of these are schema errors (the value is a well-formed string) and none
// reach a renderer as an error, so the build has to say so.
function validateReferences(recipe, sourceFile, taxonomy, platformIds) {
  const errors = [];
  const features = new Set(Object.keys(recipe?.features || {}));
  const variants = new Set(Object.keys(recipe?.variants || {}));
  const offered = new Set(effectiveCompatibleStrategies(recipe));

  for (const entry of recipe?.meta?.platforms || []) {
    const id = typeof entry === "string" ? entry : entry?.id;
    if (!platformIds.has(id)) {
      errors.push(`meta.platforms: unknown platform "${id}" (known: ${[...platformIds].join(", ")})`);
    }
  }

  for (const f of recipe?.opt_in_features || []) {
    if (!features.has(f)) errors.push(`opt_in_features: no feature "${f}" (known: ${[...features].join(", ")})`);
  }

  // Keys are an exact GPU id, already enforced by the schema; the feature names
  // inside them are not.
  for (const [hwId, list] of Object.entries(recipe?.hardware_opt_in_features || {})) {
    for (const f of list || []) {
      if (!features.has(f)) errors.push(`hardware_opt_in_features.${hwId}: no feature "${f}" (known: ${[...features].join(", ")})`);
    }
  }

  // `meta.default_variant` is a hardware-keyed map: a *value* that names no
  // variant is silently replaced by the largest fit, which is exactly the
  // choice the author wrote the key to override.
  for (const [hwKey, v] of Object.entries(recipe?.meta?.default_variant || {})) {
    if (!variants.has(v)) errors.push(`meta.default_variant.${hwKey}: no variant "${v}" (known: ${[...variants].join(", ")})`);
  }

  // Check the assembled recipe: a hardware overlay can refer to the owner's
  // original checkpoint as well as to variants it contributes itself.
  for (const [id, keys] of Object.entries(recipe.meta?.supported_variants || {})) {
    const where = `meta.supported_variants.${id}`;
    const profile = taxonomy.hardware_profiles[id];
    for (const key of keys) {
      const reason = variantUnavailableReason(recipe, key, id, profile);
      if (reason) errors.push(`${where}: ${reason}`);
    }
    const preferred = hardwareKeyedValue(recipe.meta.default_variant, profile, id);
    if (preferred == null && keys.length > 1) {
      errors.push(`${where}: multiple variants require a meta.default_variant for ${id}`);
    } else if (preferred != null && !keys.includes(preferred)) {
      errors.push(`${where}: meta.default_variant resolves to "${preferred}", which is not listed`);
    }
  }

  // `default_strategy` only takes effect on a strategy the recipe offers; on any
  // other it is ignored and the recipe opens on the TP-first heuristic instead.
  // A `single_node_*` pick is still honored at >1 node through its multi_node
  // sibling, so the check is that the strategy is offered at all.
  const ds = recipe?.default_strategy;
  if (ds && !offered.has(ds)) {
    errors.push(`default_strategy: "${ds}" is not offered by this recipe (offered: ${[...offered].join(", ") || "none"})`);
  }

  if (errors.length) {
    const rel = sourceRel(sourceFile);
    throw new Error(`Unresolvable references in ${rel}:\n  - ${errors.join("\n  - ")}`);
  }
}

// `meta.hardware.<gpu>` is the author's claim about one GPU: `verified` means
// "ran end-to-end there", `supported` means "declared so this restricted
// profile appears in the picker", `unsupported` means "known blocker".
// Whether a rendering can actually be built for that GPU is computed from
// precision, the variant `supported_hardware` allowlist and single-node fit —
// never read off that map — so the claim and the eligibility can disagree.
//
// When they do, nothing downstream notices. The browse page keeps the GPU as a
// filter facet, the recipe page prints the green ✓ badge and still offers the
// profile in the picker (declaring it is exactly what admits a restricted
// profile), and then every variant is disabled. The reader is told the model
// runs there and shown no way to run it; `?hardware=<gpu>` quietly falls back
// to a different GPU with an `adjusted` note.
//
// Same shape one level down: a variant's `hardware_overrides.<gpu>` whose own
// `supported_hardware` allowlist excludes that GPU is dead config — no
// rendering is ever built for the pair, so the override is never read.
//
// Reported, not failed: the fix belongs in the recipe YAML, which for synced
// content lives upstream (CONTRIBUTING.md), so the build names file and pair
// and keeps going.
function validateHardwareClaims(recipe, sourceFile, taxonomy) {
  // Omni recipes render through `resolveOmniCommand`, which never consults
  // variants or fit — any declared GPU produces a command, so there is nothing
  // to contradict.
  if ((recipe?.meta?.tasks || []).includes("omni")) return [];
  const profiles = taxonomy?.hardware_profiles || {};
  const declared = recipe?.meta?.hardware || {};
  const variants = Object.entries(recipe?.variants || {});
  const warnings = [];

  // The picker's own predicate, not a copy of its three conditions: when the
  // rule changes (as #1241 did), a copy keeps accepting what the builder now
  // refuses and the report goes quiet instead of naming the contradiction.
  const runsOn = (profile, variant, hwId) => variantRunsOnHardware(profile, variant, hwId);
  // Name the rule that rules it out — shared with the preset check (#1236),
  // so both name a precision gate, an allowlist, an opt-in profile and a fit
  // budget identically.
  const why = (profile, variant, hwId) => variantIncompatibleReason(profile, variant, hwId);

  for (const [hwId, state] of Object.entries(declared)) {
    if (state === "unsupported") continue;
    const profile = profiles[hwId];
    if (!profile) continue;  // unknown profile is validateHardwareKeys' error
    if (variants.some(([, v]) => runsOn(profile, v, hwId))) continue;
    const detail = variants.map(([k, v]) => `${k} (${why(profile, v, hwId)})`).join(", ") || "no variants";
    warnings.push(`meta.hardware.${hwId}: declared ${state}, but no variant runs there — ${detail}`);
  }

  for (const [variantKey, variant] of variants) {
    const allow = variant?.supported_hardware;
    if (!Array.isArray(allow) || !allow.length) continue;  // no allowlist = every GPU, nothing to contradict
    for (const hwId of Object.keys(variant?.hardware_overrides || {})) {
      if (!profiles[hwId]) continue;  // generation/brand/default keys are layered, not exact ids
      if (isVariantHardwareSupported(variant, hwId, profiles[hwId])) continue;
      warnings.push(`variants.${variantKey}.hardware_overrides.${hwId}: never read — supported_hardware is ${allow.join("/")}`);
    }
  }

  const rel = sourceRel(sourceFile);
  return warnings.map((w) => `${rel}: ${w}`);
}


// Recursively find all .yaml files under a directory
function findYamlFiles(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...findYamlFiles(full));
    } else if (entry.name.endsWith(".yaml") || entry.name.endsWith(".yml")) {
      results.push(full);
    }
  }
  return results;
}

// ── Taxonomy ──
const taxonomy = normalizeDates(readYaml(path.join(CONTENT, "taxonomy.yaml")));
writeJson("taxonomy.json", taxonomy);

// ── Platforms ── (third-party self-host targets; flat catalog)
const platformsFile = path.join(CONTENT, "platforms.yaml");
// Catalog ids, for the recipe-level `meta.platforms` check below: an entry that
// isn't here resolves to nothing and renders no Deploy option.
const platformIds = new Set();
let platformsCount = 0;
if (fs.existsSync(platformsFile)) {
  const platforms = normalizeDates(readYaml(platformsFile));
  writeJson("platforms.json", platforms);
  // `platforms.yaml` is authored content, not schema-validated: an entry that is
  // present but null (`- null`, an empty list item) would otherwise take the
  // whole build down on `.id`. Such an entry names no platform, so it adds none.
  const platformList = Array.isArray(platforms?.platforms) ? platforms.platforms : [];
  for (const p of platformList) {
    if (p?.id) platformIds.add(p.id);
  }
  // Distinct ids, not list entries: this is the number the build summary prints,
  // and it is the count of platforms the catalog can actually name. It only
  // differs from `platformList.length` for an entry with no id, which adds none.
  platformsCount = platformIds.size;
}

// ── Strategies ──
const strategiesDir = path.join(CONTENT, "strategies");
const strategies = {};
for (const file of fs.readdirSync(strategiesDir).filter((f) => f.endsWith(".yaml"))) {
  const s = normalizeDates(readYaml(path.join(strategiesDir, file)));
  strategies[s.name] = s;
  writeJson(`strategies/${s.name}.json`, s);
}
writeJson("strategies.json", strategies);
const servingStrategyCount = Object.keys(strategies).length;

// ── KV-store deployments ── (kv_store/*.yaml, deploy_type: kv_store_lb)
// They power the KV Offload row, not the Strategy row, so they publish under
// /kv_store/ and stay out of /strategies.json — but merge into the same
// in-memory map since renderCommand looks every deployment spec up by id.
const kvStoreDir = path.join(CONTENT, "kv_store");
const kvStoreDeployments = {};
for (const file of fs.readdirSync(kvStoreDir).filter((f) => f.endsWith(".yaml"))) {
  const s = normalizeDates(readYaml(path.join(kvStoreDir, file)));
  kvStoreDeployments[s.name] = s;
  strategies[s.name] = s;
  writeJson(`kv_store/${s.name}.json`, s);
}
writeJson("kv_store.json", kvStoreDeployments);

// ── Recipe schema ── generated from the taxonomy + strategies, published at
// /recipe.schema.json for editors, and enforced on every recipe below.
// KV Offload options may only use keys the renderer honours for their strategies.
const kvOffloadErrors = kvOffloadOptionErrors(taxonomy, strategies);
if (kvOffloadErrors.length) throw new Error(`Invalid kv_offload options in taxonomy.yaml:\n  - ${kvOffloadErrors.join("\n  - ")}`);

const recipeSchema = buildRecipeSchema({ taxonomy, strategies });
writeJson("recipe.schema.json", recipeSchema);
const validateRecipe = new Ajv({ allErrors: true, strict: false }).compile(recipeSchema);

// One line per problem. anyOf branches report every alternative they tried;
// keep the deepest, most specific message for each location.
function schemaErrors(errors) {
  // A bad map key fails `propertyNames` and also each alternative inside it
  // (enum / pattern, reported with propertyName set); keep only the summary.
  const badKeys = new Set(errors.filter((e) => e.keyword === "propertyNames")
    .map((e) => `${e.instancePath}|${e.params.propertyName}`));
  const out = new Set();
  for (const e of errors) {
    if (e.keyword === "anyOf" || e.keyword === "if") continue;
    if (e.keyword !== "propertyNames" && e.propertyName !== undefined
      && badKeys.has(`${e.instancePath}|${e.propertyName}`)) continue;
    const at = e.instancePath || "/";
    if (e.keyword === "additionalProperties") out.add(`unknown key "${e.params.additionalProperty}" at ${at}`);
    else if (e.keyword === "propertyNames") out.add(`key "${e.params.propertyName}" is not valid at ${at}`);
    else if (e.keyword === "enum") out.add(`${at} must be one of: ${e.params.allowedValues.slice(0, 12).join(", ")}${e.params.allowedValues.length > 12 ? ", …" : ""}`);
    else out.add(`${at} ${e.message}`);
  }
  return [...out];
}

// ── Recipes ── (walks models/<hf_org>/<hf_repo>.yaml)
const modelsDir = path.join(CONTENT, "models");

// Pre-scan: collect every recipe's hf_id so variant-promotion can detect
// collisions with standalone YAMLs (e.g. inclusionAI/Ring-1T-FP8.yaml exists
// as its own recipe, so a sibling recipe must not also promote a "Ring-1T-FP8"
// variant).
const allRecipeHfIds = new Set();
const schemaFailures = [];
for (const file of findYamlFiles(modelsDir)) {
  if (!validateRecipe(normalizeDates(readYaml(file)))) {
    schemaFailures.push(`${sourceRel(file)}:\n    - ${schemaErrors(validateRecipe.errors).join("\n    - ")}`);
  }
  const rel = path.relative(modelsDir, file);
  const parts = rel.split(path.sep);
  if (parts.length >= 2) {
    const org = parts[0];
    const repo = parts[parts.length - 1].replace(/\.(yaml|yml)$/, "");
    allRecipeHfIds.add(`${org}/${repo}`);
  }
}
if (schemaFailures.length) {
  throw new Error(`Recipes don't match the schema (SCHEMA.md, /recipe.schema.json):\n  ${schemaFailures.join("\n  ")}`);
}

function localVariants(keys, localKeys) {
  return keys.map((key) => localKeys.get(key)).filter(Boolean);
}

// Keep conditions applying to any of the checkpoint's configs, using local keys.
function contextForPromotedVariant(entries, localKeys, allowsFeature) {
  return entries.flatMap((entry) => {
    if (!entry.when) return [entry];
    const when = { ...entry.when };
    if (when.variants?.length) {
      when.variants = localVariants(when.variants, localKeys);
      if (!when.variants.length) return [];
    }
    if (when.features?.length) {
      when.features = when.features.filter(allowsFeature);
      if (!when.features.length) return [];
    }
    return [{ ...entry, when }];
  });
}

// A checkpoint can have separate per-hardware configs sharing a model_id.
// Keep each config's args and hardware selectors together, even when the
// promoted recipe renames its primary key to "default". Renderings still
// use the parent keys so their page queries reproduce the same commands.
function projectCheckpointSupport(promoted, parent, localKeys, variantsByHardware) {
  const { meta, recommended_command: { hardware, by_hardware } } = promoted;
  meta.hardware = { ...meta.hardware };
  meta.supported_variants = {};
  for (const [id, keys] of Object.entries(parent.meta.supported_variants || {})) {
    if (!by_hardware[id]) meta.hardware[id] = "unsupported";
    else meta.supported_variants[id] = localVariants(keys, localKeys);
  }
  // Derive defaults from the actual commands, including unlisted hardware
  // where the parent's recommendation may select another config.
  delete meta.default_variant;
  for (const [id, key] of Object.entries(variantsByHardware)) {
    const local = localKeys.get(key);
    const allowed = meta.supported_variants[id];
    if (allowed ? allowed.length > 1 : local !== "default") (meta.default_variant ??= {})[id] = local;
  }
  if (!Object.keys(meta.supported_variants).length) delete meta.supported_variants;
  if (meta.default_hardware) meta.default_hardware = hardware;

  // A mode tied to the family's "default" must not silently apply to the
  // checkpoint's own "default". An empty mode allowlist means unrestricted.
  if (parent.features) promoted.features = { ...parent.features };
  for (const [key, feature] of Object.entries(parent.features || {})) {
    if (!feature.modes) continue;
    const modes = {};
    for (const [name, mode] of Object.entries(feature.modes)) {
      const variants = localVariants(mode.variants || [], localKeys);
      if (!mode.variants?.length) modes[name] = mode;
      else if (variants.length) modes[name] = { ...mode, variants };
    }
    promoted.features[key] = { ...feature, modes, default_mode: modes[feature.default_mode] && feature.default_mode };
  }

  if (!parent.presets) return;
  promoted.presets = {};
  for (const [key, p] of Object.entries(parent.presets)) {
    if (!by_hardware[p.hardware]) continue;
    const profile = taxonomy.hardware_profiles[p.hardware];
    const preset = { ...p };
    if (p.variants?.length) {
      preset.variants = p.variants.filter((k) =>
        localKeys.has(k) && !variantUnavailableReason(parent, k, p.hardware, profile)).map((k) => localKeys.get(k));
      if (!preset.variants.length) continue;
    }
    // The parent's preset link may serve a different checkpoint.
    if (!localKeys.has(presetVariantKey(parent, p, profile, p.hardware))) delete preset.json;
    promoted.presets[key] = preset;
  }
}

// Write the public recipe JSON (parent or promoted) with HEAD_KEYS ordering.
function writeRecipeJson(hfId, payload) {
  const HEAD_KEYS = ["hf_id", "meta", "recommended_command"];
  const ordered = {};
  for (const k of HEAD_KEYS) if (k in payload) ordered[k] = payload[k];
  for (const [k, v] of Object.entries(payload)) if (!HEAD_KEYS.includes(k)) ordered[k] = v;
  writeJson(`${hfId}.json`, ordered);
  return ordered;
}

// Render a family or checkpoint's hardware × strategy matrix. Keep the key
// chosen on each hardware profile so the metadata matches the commands.
//
// `altBaseHfId` is the base directory for written files — the parent recipe's
// hf_id, or a promoted variant's hf_id (e.g. zai-org/GLM-5.1-FP8). Output:
//
//   /<base>.json                          (parent — written by caller)
//   /<base>/strategies/<s>.json           (default-hw alternatives — legacy path)
//   /<base>/hw/<hw>.json                  (per-hw recommended + alternatives index)
//   /<base>/hw/<hw>/strategies/<s>.json   (per-(hw, strategy) — non-default hw only)
//
// The default-hw entry in `by_hardware` re-uses the legacy `/strategies/`
// paths to avoid duplicating identical files; non-default hw entries each get
// their own `/hw/<hw>/strategies/` subtree.
function renderAndWriteVariant(recipe, keys, altBaseHfId, strategies, taxonomy) {
  const hwProfiles = taxonomy.hardware_profiles || {};
  const isParentEndpoint = altBaseHfId === recipe.hf_id;
  const shared = !isParentEndpoint && keys.length > 1;
  const variantKey = isParentEndpoint ? "default" : pickCheckpointVariant(recipe, keys, hwProfiles);
  const variant = recipe.variants?.[variantKey];
  if (!variant) return null;
  if ((recipe.meta?.tasks || []).includes("omni")) return null;

  // Hardware/strategy compatibility can shrink between recipe revisions.
  // Clear this variant's generated subtree so removed targets do not survive
  // as stale, directly-addressable JSON files from an earlier build.
  fs.rmSync(path.join(PUBLIC, altBaseHfId), { recursive: true, force: true });

  const supported = recipe.meta?.supported_variants;
  const preferredHw = isParentEndpoint && supported
    ? pickLinkedSelection(recipe, null, null, hwProfiles).hwId
    : pickDefaultHardware(hwProfiles, variant, recipe, variantKey);
  if (!preferredHw && !isParentEndpoint) return null;
  // Mirror the UI rule: `restricted` profiles (TPU, etc.) only surface for
  // recipes that explicitly opt in via `meta.hardware.<id>`. Otherwise we'd
  // emit speculative TPU commands for every NVIDIA recipe.
  const declaredHw = recipe.meta?.hardware || {};
  // Only the parent family endpoint may offer a sibling precision. A promoted
  // checkpoint can itself be named "default" but must keep that checkpoint.
  const compatibleHw = keys.flatMap((key) => listCompatibleHardware(hwProfiles, recipe.variants[key], recipe, key))
    .filter((id) => !hwProfiles[id]?.restricted || id in declaredHw);
  // Ensure the default is first and render each hardware only once.
  const hwIds = [...new Set([preferredHw, ...compatibleHw].filter(Boolean))];

  // Render every (variant × hardware) combo up front.
  const renderedByHw = {};
  for (const hwId of hwIds) {
    const key = shared
      ? pickCheckpointVariant(recipe, keys, hwProfiles, hwId)
      : variantKey;
    const built = buildVariantRendering(recipe, key, hwId, strategies, taxonomy, isParentEndpoint);
    if (built) renderedByHw[hwId] = built;
  }
  if (isParentEndpoint && supported) {
    for (const id of Object.keys(supported)) {
      if (!renderedByHw[id]) {
        throw new Error(`${recipe.hf_id}: meta.supported_variants.${id}: no renderable strategy for the default variant`);
      }
    }
  }
  const defaultHw = (supported || shared) && !renderedByHw[preferredHw] ? Object.keys(renderedByHw)[0] : preferredHw;
  if (!renderedByHw[defaultHw]) return null;

  const byHardware = {};
  const variantsByHardware = {};
  for (const [hwId, { recommended, alternatives }] of Object.entries(renderedByHw)) {
    const isDefault = hwId === defaultHw;
    const stratDir = isDefault
      ? `${altBaseHfId}/strategies`
      : `${altBaseHfId}/hw/${hwId}/strategies`;
    const altLinks = {};
    for (const [s, rendered] of Object.entries(alternatives)) {
      const altPath = `${stratDir}/${s}.json`;
      writeJson(altPath, rendered);
      altLinks[s] = `/${altPath}`;
    }
    if (Object.keys(altLinks).length) recommended.alternatives = altLinks;

    const hwPath = `${altBaseHfId}/hw/${hwId}.json`;
    writeJson(hwPath, recommended);
    byHardware[hwId] = `/${hwPath}`;
    variantsByHardware[hwId] = recommended.variant;
  }

  // Parent's recommended_command = default-hw rendering + by_hardware index.
  // Shallow clone so the on-disk per-hw default file stays clean of the index.
  const recommended = { ...renderedByHw[defaultHw].recommended, by_hardware: byHardware };
  return { recommended, variantsByHardware, variantKey };
}

// Every tuned preset rendered at each of its points, so agents can read the
// exact commands of a non-default preset or point without the builder:
//   /<hf_id>/presets/<key>.json = { preset meta, points: { <point|default>: rendering } }
// Variant: the preset's first listed one, else the one that GPU's page link
// opens on (`meta.default_variant`, else `default` when it runs there).
// Strategy: the preset's, else the one its page link opens on.
function writePresetRenderings(recipe, hfId, strategies, taxonomy) {
  const written = {};
  for (const [key, p] of Object.entries(recipe.presets || {})) {
    const hwId = p.hardware;
    const hwProfile = taxonomy.hardware_profiles?.[hwId] || {};
    // A preset that names its own hardware can't publish a variant the recipe
    // says doesn't run there: fall back exactly as the builder does when the
    // reader opens this hardware without a `?variant=`. Sources that omit
    // `variants:` used to get `default` unconditionally, which wrote commands
    // serving, e.g., an NVFP4 checkpoint on an H200 the recipe excludes it from.
    const variantKey = presetVariantKey(recipe, p, hwProfile, hwId);
    const variant = recipe.variants?.[variantKey];
    if (!variant) continue;
    // Match the page when the preset leaves its strategy implicit. On a
    // listed profile, never publish a fallback as the requested preset.
    const scoped = recipe.meta?.supported_variants?.[hwId];
    let strategy = p.strategy;
    if (!strategy || scoped) {
      const query = new URLSearchParams({ hardware: hwId, variant: variantKey, preset: key });
      const { selection } = resolveSelection(recipe, query, strategies, taxonomy);
      if (scoped && selection.preset !== key) continue;
      strategy = selection.strategy;
    }
    const deploy = strategies[strategy]?.deploy_type;
    const feats = defaultFeaturesFor(recipe, hwId, variantKey);
    const points = presetPoints(p);
    const out = {};
    for (const pt of points.length ? points : [null]) {
      let nc = 1;
      let pdNodes = null;
      if (deploy === "pd_cluster") {
        pdNodes = pickPdNodes(hwProfile, variant, recipe, strategies, hwId, key, pt?.key, variantKey);
        if (pdNodes === "skip") continue;
      } else if (deploy === "multi_node") {
        nc = Math.max(2, nodesForStrategy(recipe, strategy, hwProfile.gpu_count, hwId));
      }
      const rendered = renderCommand(recipe, variantKey, strategy, hwId, nc, feats, strategies, taxonomy, pdNodes, null, key, pt?.key, true);
      if (!rendered) continue;
      out[pt?.key || "default"] = { ...(pt ? { label: pt.label, ...(pt.concurrency ? { concurrency: pt.concurrency } : {}) } : {}), ...rendered };
    }
    if (!Object.keys(out).length) continue;
    const rel = `${hfId}/presets/${key}.json`;
    writeJson(rel, {
      preset: key,
      label: p.label,
      hardware: hwId,
      strategy,
      variant: variantKey,
      ...(p.workload ? { workload: p.workload } : {}),
      default: !!p.default,
      ...(p.source ? { source: p.source } : {}),
      ...(p.image ? { image: presetImage(p.image) } : {}),
      ...(points.length ? { default_point: (points.find((x) => x.default) || points[0]).key } : {}),
      points: out,
    });
    written[key] = `/${rel}`;
  }
  return written;
}

// KV-store deployment ids a preset's `select.kv_offload` may name.
const kvStoreIds = Object.keys(strategies).filter((id) => strategies[id]?.deploy_type === "kv_store_lb");

const recipes = [];
const promotedIndexEntries = [];
const claimWarnings = [];
let promotedCount = 0;
let collisionCount = 0;

for (const file of findYamlFiles(modelsDir)) {
  const r = normalizeDates(readYaml(file));
  if (hasManualModelScopeEnv(r)) {
    console.warn(`  ⚠ ${sourceRel(file)}: migrate VLLM_USE_MODELSCOPE to the variant's hub field`);
  }
  if (Object.values(r.variants || {}).some((variant) => taxonomy.model_hubs?.[variant.hub]?.process_wide) && hasExternalModelReference(r)) {
    console.warn(`  ⚠ ${sourceRel(file)}: The selected model hub is process-wide; verify external draft/tokenizer availability`);
  }
  validateFeatureModes(r, file);
  validateFrontends(r, file, taxonomy);
  validateHardwareKeys(r, file, taxonomy, strategies);
  validateReferences(r, file, taxonomy, platformIds);
  claimWarnings.push(...validateHardwareClaims(r, file, taxonomy));
  const presetErrors = validatePresets(r, taxonomy, effectiveCompatibleStrategies(r), kvStoreIds, strategies.pd_cluster?.connectors);
  if (presetErrors.length) throw new Error(`Invalid presets in ${sourceRel(file)}:\n  - ${presetErrors.join("\n  - ")}`);
  const contextErrors = validateContextEntries(r);
  if (contextErrors.length) throw new Error(`Invalid notes/troubleshooting in ${sourceRel(file)}:\n  - ${contextErrors.join("\n  - ")}`);
  // Authoring warnings (SCHEMA.md): the build still succeeds.
  const missingSections = missingGuideSections(r);
  if (missingSections.length) {
    console.warn(`  ⚠ ${sourceRel(file)}: guide has no ${missingSections.map((name) => `## ${name}`).join(" or ")} section`);
  }
  // Derive HF identity from path. Only `hf_id` is exposed in the public JSON;
  // `org` and `repo` are trivially `hf_id.split("/")` for consumers.
  const rel = path.relative(modelsDir, file);
  const parts = rel.split(path.sep);
  let hfOrg = "";
  let hfRepo = "";
  if (parts.length >= 2) {
    hfOrg = parts[0];
    hfRepo = parts[parts.length - 1].replace(/\.(yaml|yml)$/, "");
    r.hf_id = `${hfOrg}/${hfRepo}`;
  }
  // Pre-render the canonical deploy command (default variant) so agents don't
  // have to reimplement command-synthesis. Mirrors the website's default
  // selections.
  const parentHfId = `${hfOrg}/${hfRepo}`;
  const family = renderAndWriteVariant(r, Object.keys(r.variants || {}), parentHfId, strategies, taxonomy);
  if (family) r.recommended_command = family.recommended;
  // Each preset at each point, written into the subtree rebuilt above, with a
  // `json:` pointer on the recipe's own preset entry.
  for (const [key, link] of Object.entries(writePresetRenderings(r, parentHfId, strategies, taxonomy))) {
    r.presets[key] = { ...r.presets[key], json: link };
  }

  // Promote each variant whose `model_id` points at a distinct HF repo to its
  // own top-level JSON endpoint, mirroring the HF URL convention. `default` is
  // included: a recipe may default to a differently-named checkpoint (this
  // recipe's own id stays the parent path, rendered above), and that HF id
  // needs an endpoint too — a default pointing back at the parent id is caught
  // by the collision check below. Renderings for promoted variants are gathered
  // here and written after the parent JSON so we can store `json:` pointers in
  // parent.variants.<v>.
  // A checkpoint can have separate configs sharing its model_id (one per
  // hardware, say). They share one endpoint, so render them together: one at a
  // time, each would clear the files the previous one wrote.
  const scoped = r.meta.supported_variants;
  const groups = new Map();
  for (const [variantKey, variantCfg] of Object.entries(r.variants || {})) {
    const variantModelId = variantCfg?.model_id;
    if (!variantModelId || typeof variantModelId !== "string" || !variantModelId.includes("/")) continue;
    if (allRecipeHfIds.has(variantModelId)) {
      // A standalone recipe at models/<variantModelId>.yaml exists — let it win.
      console.warn(`  ⚠ skipping variant promotion: ${variantModelId} (variant of ${parentHfId}) collides with standalone recipe`);
      collisionCount++;
      continue;
    }
    if (!groups.has(variantModelId)) groups.set(variantModelId, []);
    groups.get(variantModelId).push(variantKey);
  }

  const promotedRenderings = [];
  for (const keys of groups.values()) {
    const variantModelId = r.variants[keys[0]].model_id;
    const built = renderAndWriteVariant(r, keys, variantModelId, strategies, taxonomy);
    if (!built) {
      // The subtree was cleared above. Also remove a stale top-level file if
      // a new allowlist left the checkpoint with no hardware to serve it on.
      if (scoped || keys.length > 1) fs.rmSync(path.join(PUBLIC, `${variantModelId}.json`), { force: true });
      continue;
    }
    const { recommended, variantsByHardware, variantKey } = built;
    const projected = scoped || keys.length > 1;
    const variantKeys = keys.filter((key) => !projected || Object.keys(variantsByHardware)
      .some((id) => !variantUnavailableReason(r, key, id, taxonomy.hardware_profiles[id])));
    // Every config can be ruled out, e.g. by `meta.hardware: unsupported`.
    if (!variantKeys.length) {
      fs.rmSync(path.join(PUBLIC, variantModelId), { recursive: true, force: true });
      fs.rmSync(path.join(PUBLIC, `${variantModelId}.json`), { force: true });
      continue;
    }
    const primary = ["default", variantKey, recommended.variant].find((key) => variantKeys.includes(key));
    const localKeys = new Map(variantKeys.map((key) => [key, key === primary ? "default" : key]));
    // Only a single-config endpoint can lift a variant's install to the model.
    let install;
    if (localKeys.size === 1) {
      const cfg = r.variants[primary];
      const docker = computeDockerMeta(r, cfg, taxonomy.hardware_profiles[recommended.hardware], recommended.hardware);
      if (cfg.install || !docker.dockerEnabled) install = synthesizeInstall(r, cfg, docker);
    }
    promotedRenderings.push({ variantModelId, projected, primary, recommended, variantsByHardware, localKeys, install });
  }

  // Annotate parent variants with `json:` pointers so consumers can navigate.
  if (r.variants) {
    for (const { localKeys, variantModelId } of promotedRenderings) {
      for (const key of localKeys.keys()) r.variants[key] = { ...r.variants[key], json: `/${variantModelId}.json` };
    }
  }

  // Preserve the raw install toggles until every rendering is complete.
  // Replace the raw `model.install` config with the synthesized commands so
  // JSON consumers see the rendered one-liners (pip + docker) plus any
  // `extras` from `dependencies`. The raw toggle config is internal-only.
  // `dependencies` is the YAML-authored source — drop it from the public JSON
  // since `model.install.extras` already carries the same data verbatim.
  const install = synthesizeInstall(r);
  if (r.model) {
    const { install: _drop, ...rest } = r.model;
    r.model = install ? { ...rest, install } : rest;
  } else if (install) {
    r.model = { install };
  }
  delete r.dependencies;

  // strategy_overrides, compatible_strategies, default_strategy are synthesis
  // inputs whose effects are already baked into recommended_command + the
  // per-strategy alternative files (whose keys are the compatible_strategies
  // set; the recommended one comes from default_strategy). Drop AFTER all
  // renderings (parent + promoted) have run — buildVariantRendering reads
  // them. The YAML on GitHub is the source of truth for anyone re-synthesizing.
  delete r.strategy_overrides;
  delete r.compatible_strategies;
  delete r.default_strategy;
  // Which repo owns this recipe (and which overlays merged into it), so agents
  // can trace a command back to the YAML that produced it.
  r.source = provenance[parentHfId] || null;
  // Brands no variant lists mean "no recipe yet", not "unsupported".
  const coverage = recipeCoverage({ ...r, hf_id: parentHfId }, taxonomy);
  if (coverage) r.coverage = coverage;
  // JSON at /<org>/<repo>.json — mirrors HF URL scheme.
  const out = writeRecipeJson(parentHfId, r);
  recipes.push(out);

  // Keep each config's own constraints on shared checkpoints. A global model
  // override would otherwise leak the primary config into the other ones.
  for (const { primary, projected, localKeys, variantModelId, recommended, variantsByHardware, install } of promotedRenderings) {
    const variants = {};
    for (const [key, local] of localKeys) {
      const { model_id, json, ...config } = r.variants[key];
      variants[local] = config;
    }
    const variantCfg = localKeys.size === 1 ? variants.default : {};
    const promoted = {
      ...r,
      hf_id: variantModelId,
      meta: { ...r.meta, derived_from: parentHfId, variant: primary },
      model: {
        ...r.model,
        model_id: variantModelId,
        base_args: variantCfg.base_args ?? r.model?.base_args,
        ...(install && { install }),
      },
      variants,
      recommended_command: recommended,
    };
    if (projected) projectCheckpointSupport(promoted, r, localKeys, variantsByHardware);
    const model = promoted.model;
    const configs = Object.values(variants);
    // A limit every config has holds for the checkpoint.
    const floors = configs.map((cfg) => cfg.min_vllm_version);
    const floor = floors.every(Boolean) && floors.reduce((a, b) => versionBelow(b, a) ? b : a);
    if (floor && (!model.min_vllm_version || versionBelow(model.min_vllm_version, floor))) {
      model.min_vllm_version = floor;
    }
    if (configs.every((cfg) => cfg.supported_frontends)) {
      const limit = { supported_frontends: configs.flatMap((cfg) => cfg.supported_frontends) };
      model.default_frontend = resolveFrontend(r, undefined, taxonomy, limit);
      for (const id of Object.keys(taxonomy.frontends)) {
        if (!isFrontendSupported(r, id, limit)) model[`${id}_frontend`] = "unsupported";
      }
    }
    const allowsFeature = (key) => configs.some((cfg) => isFeatureAllowedForVariant(cfg, key));
    if (configs.every((cfg) => cfg.supported_features)) {
      promoted.features = Object.fromEntries(Object.entries(promoted.features || {}).filter(([key]) => allowsFeature(key)));
      if (r.opt_in_features) promoted.opt_in_features = r.opt_in_features.filter(allowsFeature);
      if (r.hardware_opt_in_features) {
        promoted.hardware_opt_in_features = Object.fromEntries(Object.entries(r.hardware_opt_in_features)
          .map(([hw, keys]) => [hw, keys.filter(allowsFeature)]));
      }
    }
    for (const kind of CONTEXT_KINDS) {
      if (r[kind]) promoted[kind] = contextForPromotedVariant(r[kind], localKeys, allowsFeature);
    }
    writeRecipeJson(variantModelId, promoted);
    promotedIndexEntries.push({
      hf_id: variantModelId,
      title: promoted.meta?.title,
      provider: promoted.meta?.provider,
      derived_from: parentHfId,
      url: r.meta.supported_variants ? `/${variantModelId}` : `/${parentHfId}`,
    });
    promotedCount++;
  }
}

// /models.json — slim discovery index (~5 KB). For agents that want to
// enumerate recipes and follow links; per-recipe data lives at
// `/<hf_id>.json` (the `json` pointer below). Promoted variants (e.g.
// zai-org/GLM-5.1-FP8) appear alongside parents so consumers can discover
// them directly.
const index = [
  ...recipes.map((r) => ({
    hf_id: r.hf_id,
    title: r.meta.title,
    provider: r.meta.provider,
    url: `/${r.hf_id}`,
    json: `/${r.hf_id}.json`,
  })),
  ...promotedIndexEntries.map((e) => ({
    hf_id: e.hf_id,
    title: e.title,
    provider: e.provider,
    url: e.url,
    json: `/${e.hf_id}.json`,
    derived_from: e.derived_from,
  })),
];
writeJson("models.json", index);

// ── Quickstart ──
const quickstartDir = path.join(CONTENT, "quickstart");
if (fs.existsSync(quickstartDir)) {
  for (const file of fs.readdirSync(quickstartDir).filter((f) => f.endsWith(".yaml"))) {
    const q = normalizeDates(readYaml(path.join(quickstartDir, file)));
    writeJson(`quickstart/${q.hardware_profile}.json`, q);
  }
}

const rcCount = recipes.filter((r) => r.recommended_command).length;
const altCount = recipes.reduce(
  (n, r) => n + Object.keys(r.recommended_command?.alternatives || {}).length, 0
);
const hwIndexedCount = recipes.reduce(
  (n, r) => n + Object.keys(r.recommended_command?.by_hardware || {}).length, 0
);
console.log(
  `✓ JSON API: ${recipes.length} models (${rcCount} with recommended_command, ${altCount} default-hw alternatives, ${hwIndexedCount} per-hw renderings), ${promotedCount} promoted variants, ${servingStrategyCount} strategies, ${Object.keys(kvStoreDeployments).length} kv-store deployments, ${platformsCount} platforms` +
  (collisionCount ? ` (${collisionCount} variant collision${collisionCount > 1 ? "s" : ""} skipped)` : "")
);
for (const warning of claimWarnings) console.warn(`  ⚠ ${warning}`);
console.log(`  /models.json`);
console.log(`  /{hf_id}.json                                (e.g. /moonshotai/Kimi-K2.5.json)`);
console.log(`  /{hf_id}/strategies/{strategy}.json          (default-hw alternatives)`);
console.log(`  /{hf_id}/hw/{hw}.json                        (per-hardware rendering)`);
console.log(`  /{hf_id}/hw/{hw}/strategies/{strategy}.json  (per-(hw, strategy) alternatives)`);
console.log(`  /{variant_hf_id}.json                        (promoted variants, e.g. /zai-org/GLM-5.1-FP8.json)`);
console.log(`  /strategies.json`);
console.log(`  /kv_store.json`);
console.log(`  /kv_store/{id}.json                          (per-deployment spec)`);
console.log(`  /taxonomy.json`);
console.log(`  /platforms.json`);
