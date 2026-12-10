import entries from "../../changelog.json";

// Upstream commits that changed recipes, newest first (scripts/update-changelog.mjs).
export const changelog = entries;

export function commitUrl(e) {
  return `https://github.com/${e.repo}/commit/${e.sha}`;
}

export function changeUrl(e) {
  return e.pr ? `https://github.com/${e.repo}/pull/${e.pr}` : commitUrl(e);
}

export function recipeChanges(hfId) {
  return entries.filter((e) => e.recipes.some((r) => r.id === hfId));
}
