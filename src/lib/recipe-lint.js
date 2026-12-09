// Authoring checks the build reports as warnings: things a recipe can get
// wrong that the schema can't express. Pure functions, so tests can call them.

import { pickDefaultHardware } from "./command-synthesis.js";

/**
 * The page and the JSON API open on `pickDefaultHardware` for the default
 * variant. When the recipe declares `verified` hardware that this variant can
 * land on, but opens elsewhere, the reader never sees the "Verified on <hw>"
 * badge. Returns `{ opensOn, verified }` (the verified ids `default_hardware`
 * could select) when that happens, else null. Verified hardware only another
 * variant runs on (an Ascend checkpoint, say) is not counted: naming it in
 * `default_hardware` would fall through anyway.
 */
export function unverifiedDefaultHardware(recipe, hwProfiles) {
  const variant = recipe?.variants?.default;
  if (!variant) return null;
  if ((recipe.meta?.tasks || []).includes("omni")) return null;
  const verifiedIds = Object.entries(recipe.meta?.hardware || {})
    .filter(([, state]) => state === "verified")
    .map(([id]) => id);
  if (!verifiedIds.length) return null;
  const opensOn = pickDefaultHardware(hwProfiles, variant, recipe);
  if (verifiedIds.includes(opensOn)) return null;
  const reachable = verifiedIds.filter((id) => pickDefaultHardware(
    hwProfiles,
    variant,
    { ...recipe, meta: { ...recipe.meta, default_hardware: id } },
  ) === id);
  return reachable.length ? { opensOn, verified: reachable } : null;
}

/** The `## ` guide sections every recipe should have (SCHEMA.md → guide). */
export const REQUIRED_GUIDE_SECTIONS = ["Prerequisites", "References"];

/** Required `## ` sections missing from the recipe's guide, in order. */
export function missingGuideSections(recipe) {
  const guide = typeof recipe?.guide === "string" ? recipe.guide : "";
  const headings = new Set(
    [...guide.matchAll(/^##[ \t]+(.+?)[ \t]*$/gm)].map((m) => m[1].toLowerCase()),
  );
  return REQUIRED_GUIDE_SECTIONS.filter((name) => !headings.has(name.toLowerCase()));
}
