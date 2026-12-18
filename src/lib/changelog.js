import entries from "../../changelog.json";
import { loadHidden } from "../../scripts/lib/content-sources.mjs";

// Upstream commits that changed recipes, newest first (scripts/update-changelog.mjs).
// A commit touching a recipe RECIPES_HIDDEN keeps off this deployment is left
// out whole, since its title may name that recipe.
const hidden = loadHidden();
export const changelog = entries.filter((e) => !e.recipes.some((r) => hidden.has(r.id.toLowerCase())));

export function commitUrl(e) {
  return `https://github.com/${e.repo}/commit/${e.sha}`;
}

export function changeUrl(e) {
  return e.pr ? `https://github.com/${e.repo}/pull/${e.pr}` : commitUrl(e);
}

export function recipeChanges(hfId) {
  return changelog.filter((e) => e.recipes.some((r) => r.id === hfId));
}
