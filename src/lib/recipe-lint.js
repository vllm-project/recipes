// Authoring checks the build reports as warnings: things a recipe can get
// wrong that the schema can't express. Pure functions, so tests can call them.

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
