// Authoring warnings from src/lib/recipe-lint.js: a default hardware that
// misses the recipe's verified hardware, and missing guide sections.
import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";
import yaml from "js-yaml";
import { missingGuideSections, unverifiedDefaultHardware } from "../src/lib/recipe-lint.js";

const profiles = yaml.load(fs.readFileSync("taxonomy.yaml", "utf8")).hardware_profiles;

const recipe = (meta = {}, variants = { default: { precision: "bf16", vram_minimum_gb: 12 } }) => ({
  meta: { title: "t", tasks: ["multimodal"], ...meta },
  model: { model_id: "org/model" },
  variants,
});

test("verified only on a restricted GPU while the page opens on H200", () => {
  assert.deepEqual(
    unverifiedDefaultHardware(recipe({ hardware: { rtx_4090: "verified" } }), profiles),
    { opensOn: "h200", verified: ["rtx_4090"] },
  );
});

test("default_hardware naming the verified GPU clears the warning", () => {
  const r = recipe({ hardware: { rtx_4090: "verified" }, default_hardware: "rtx_4090" });
  assert.equal(unverifiedDefaultHardware(r, profiles), null);
});

test("no verified hardware, or the default is verified: nothing to report", () => {
  assert.equal(unverifiedDefaultHardware(recipe(), profiles), null);
  assert.equal(unverifiedDefaultHardware(recipe({ hardware: { h200: "verified", b200: "verified" } }), profiles), null);
});

test("verified hardware only another variant runs on is not offered", () => {
  const r = recipe({ hardware: { ascend_910c: "verified" } }, {
    default: { precision: "nvfp4", vram_minimum_gb: 12 },
    ascend: { precision: "bf16", vram_minimum_gb: 24, supported_hardware: ["ascend_910c"] },
  });
  assert.equal(unverifiedDefaultHardware(r, profiles), null);
});

test("omni recipes are skipped", () => {
  assert.equal(unverifiedDefaultHardware(recipe({ tasks: ["omni"], hardware: { rtx_4090: "verified" } }), profiles), null);
});

test("guide sections: Prerequisites and References, case-insensitive", () => {
  assert.deepEqual(missingGuideSections({}), ["Prerequisites", "References"]);
  assert.deepEqual(missingGuideSections({ guide: "## Overview\n\n## references\n- x\n" }), ["Prerequisites"]);
  assert.deepEqual(missingGuideSections({ guide: "## Prerequisites\n## References \n" }), []);
  // A deeper heading does not count.
  assert.deepEqual(missingGuideSections({ guide: "## Prerequisites\n### References\n" }), ["References"]);
});
