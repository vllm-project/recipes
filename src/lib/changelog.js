import entries from "../../changelog.json";
import { loadHidden } from "../../scripts/lib/content-sources.mjs";

// Upstream commits that changed recipes, newest first (scripts/update-changelog.mjs),
// without the recipes RECIPES_HIDDEN keeps off this deployment.
const hidden = loadHidden();
export const changelog = entries
  .map((e) => ({ ...e, recipes: e.recipes.filter((r) => !hidden.has(r.id.toLowerCase())) }))
  .filter((e) => e.recipes.length);

export function commitUrl(e) {
  return `https://github.com/${e.repo}/commit/${e.sha}`;
}

export function changeUrl(e) {
  return e.pr ? `https://github.com/${e.repo}/pull/${e.pr}` : commitUrl(e);
}

export function recipeChanges(hfId) {
  return changelog.filter((e) => e.recipes.some((r) => r.id === hfId));
}
