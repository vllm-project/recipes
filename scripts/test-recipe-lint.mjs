// Authoring warnings from src/lib/recipe-lint.js: missing guide sections.
import assert from "node:assert/strict";
import { test } from "node:test";
import { missingGuideSections } from "../src/lib/recipe-lint.js";

test("guide sections: Prerequisites and References, case-insensitive", () => {
  assert.deepEqual(missingGuideSections({}), ["Prerequisites", "References"]);
  assert.deepEqual(missingGuideSections({ guide: "## Overview\n\n## references\n- x\n" }), ["Prerequisites"]);
  assert.deepEqual(missingGuideSections({ guide: "## Prerequisites\n## References \n" }), []);
  // A deeper heading does not count.
  assert.deepEqual(missingGuideSections({ guide: "## Prerequisites\n### References\n" }), ["References"]);
});
