import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import yaml from "js-yaml";
import { groupGpuCounts } from "../src/lib/gpu-counts.js";

const { hardware_profiles: profiles } = yaml.load(readFileSync("taxonomy.yaml", "utf8"));
const entries = Object.entries(profiles).filter(([, p]) => p.gpu_model);

test("count groups retain concrete IDs and per-device memory", () => {
  for (const count of [1, 2, 4, 8]) {
    const groups = groupGpuCounts(entries, "none", count, () => true);
    assert.equal(groups.length, 5);
    for (const { target, choices } of groups) {
      assert.deepEqual(choices.map(([, p]) => p.gpu_count), [1, 2, 4, 8]);
      assert.equal(target[1].gpu_count, count);
      for (const [, p] of choices) {
        assert.equal(p.vram_gb / p.gpu_count, choices[0][1].vram_gb / choices[0][1].gpu_count);
        if (p.gpu_count !== 8) assert.equal(p.restricted, true);
      }
    }
  }
});

test("use the active profile, then a supported count, without adding hidden profiles", () => {
  const subset = entries.filter(([id]) => ["rtx_pro_6000_4x", "rtx_pro_6000_8x", "h100", "h100_4x"].includes(id));
  const groups = groupGpuCounts(subset, "rtx_pro_6000_4x", 4, (id) => id !== "h100_4x");
  assert.deepEqual(groups.map((g) => g.target[0]), ["h100", "rtx_pro_6000_4x"]);
  assert.equal(groups[1].choices.length, 2);
  assert.equal(groupGpuCounts([["h100", profiles.h100]], "", 1, () => false)[0].choices.length, 1);
});
