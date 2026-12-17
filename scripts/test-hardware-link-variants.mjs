import assert from "node:assert/strict";
import { test } from "node:test";
import { pickLinkedVariant } from "../src/lib/command-synthesis.js";
import { applyBuilderQueryUpdates } from "../src/lib/selection-params.js";

test("builder navigation resets PD coordinates only when the deployment changes", () => {
  const linked = "prefill_instance=1&decode_instance=2&prefill_rank=1&decode_rank=3";
  for (const [field, value] of Object.entries({
    hardware: "ascend_950dt", strategy: "pd_cluster", variant: "fp8", preset: "alternate", point: "high",
  })) {
    const params = new URLSearchParams(linked);
    assert.equal(applyBuilderQueryUpdates(params, { [field]: value }), true, field);
    assert.equal(params.toString(), new URLSearchParams({ [field]: value }).toString());
    const current = new URLSearchParams(`${linked}&${params}`);
    assert.equal(applyBuilderQueryUpdates(current, { [field]: value }), false, field);
    assert.equal(current.get("prefill_rank"), "1");
    assert.equal(applyBuilderQueryUpdates(current, { [field]: "" }), true, field);
    assert.equal(current.size, 0);
  }
  const params = new URLSearchParams(linked);
  assert.equal(applyBuilderQueryUpdates(params, { prefill_instance: "2", features: "mtp" }), false);
  assert.deepEqual(Object.fromEntries(params), { prefill_instance: "2", decode_instance: "2", prefill_rank: "1", decode_rank: "3", features: "mtp" });
});

const profiles = {
  h100: {
    brand: "NVIDIA", generation: "hopper", compute_arch: "sm90",
    gpu_count: 1, vram_gb: 80, scalable: false,
  },
  example_npu_fp16: {
    brand: "Huawei", generation: "npu", gpu_count: 1,
    vram_gb: 48, scalable: false, restricted: true,
  },
  ascend_910b: {
    brand: "Huawei", generation: "npu", gpu_count: 1,
    vram_gb: 64, scalable: false, restricted: true,
  },
  example_npu_bf16: {
    brand: "Huawei", generation: "npu", gpu_count: 1,
    vram_gb: 32, scalable: false, restricted: true,
  },
};

const recipe = {
  meta: {
    hardware: {
      example_npu_fp16: "supported",
      ascend_910b: "supported",
      example_npu_bf16: "supported",
    },
  },
  variants: {
    default: {
      // Mirrors the real PaddleOCR-VL core recipe: BF16 is generic (no allowlist).
      precision: "bf16", vram_minimum_gb: 2,
    },
    ascend_fp16: {
      precision: "fp16", vram_minimum_gb: 3, supported_hardware: ["example_npu_fp16"],
    },
    ascend_fp16_eager: {
      precision: "fp16", vram_minimum_gb: 3, supported_hardware: ["example_npu_fp16"],
    },
    ascend_bf16: {
      precision: "bf16", vram_minimum_gb: 3,
      supported_hardware: ["ascend_910b", "example_npu_bf16"],
    },
  },
};

test("runnable default survives exact NPU variants", () => {
  assert.equal(pickLinkedVariant(recipe, null, "example_npu_fp16", profiles), "default");
  assert.equal(pickLinkedVariant(recipe, null, "ascend_910b", profiles), "default");
  assert.equal(pickLinkedVariant(recipe, null, "example_npu_bf16", profiles), "default");
});

test("explicit variant selection is never silently replaced", () => {
  assert.equal(pickLinkedVariant(recipe, "default", "example_npu_fp16", profiles), "default");
  assert.equal(pickLinkedVariant(recipe, "ascend_fp16", "example_npu_bf16", profiles), "ascend_fp16");
});

test("GPU and absent/invalid links keep their normal default", () => {
  assert.equal(pickLinkedVariant(recipe, null, "h100", profiles), "default");
  assert.equal(pickLinkedVariant(recipe, null, "missing-device", profiles), "default");
  assert.equal(pickLinkedVariant(recipe, null, null, profiles), "default");
});

test("restricted hardware cannot be enabled without recipe opt-in", () => {
  const undeclared = {
    ...recipe,
    meta: { hardware: { ascend_910b: "supported" } },
  };
  assert.equal(pickLinkedVariant(undeclared, null, "example_npu_fp16", profiles), "default");
  assert.equal(pickLinkedVariant(undeclared, null, "example_npu_bf16", profiles), "default");
});

test("author default_variant may override automatic exact-hardware selection", () => {
  const preferred = {
    ...recipe,
    meta: {
      ...recipe.meta,
      default_variant: { example_npu_fp16: "ascend_fp16_eager" },
    },
  };
  assert.equal(pickLinkedVariant(preferred, null, "example_npu_fp16", profiles), "ascend_fp16_eager");
});

test("a generic BF16 model without an exact hardware variant stays on default", () => {
  const generic = { ...recipe, variants: { default: recipe.variants.default } };
  assert.equal(pickLinkedVariant(generic, null, "example_npu_fp16", profiles), "default");
});

test("incompatible default prefers exact hardware match", () => {
  const incompatible = { ...recipe, variants: { ...recipe.variants, default: { ...recipe.variants.default, supported_hardware: ["h100"] } } };
  assert.equal(pickLinkedVariant(incompatible, null, "example_npu_fp16", profiles), "ascend_fp16");
});

test("Ascend overlay recommendation wins while explicit default is retained", () => {
  const recommended = { ...recipe, meta: { ...recipe.meta, default_variant: { ascend_910b: "ascend_bf16" } } };
  assert.equal(pickLinkedVariant(recommended, null, "ascend_910b", profiles), "ascend_bf16");
  assert.equal(pickLinkedVariant(recommended, "default", "ascend_910b", profiles), "default");
});

test("a linked preset keeps a variant it covers over the hardware recommendation", () => {
  // The builder writes `?hardware=&preset=` without `variant=default`; the
  // link must not swap to `default_variant` and drop the preset it names.
  const withPresets = {
    ...recipe,
    meta: { ...recipe.meta, default_variant: { ascend_910b: "ascend_bf16" } },
    presets: {
      core: { label: "Core", hardware: "ascend_910b", variants: ["default"], default: true },
      anyVariant: { label: "Any", hardware: "ascend_910b" },
      elsewhere: { label: "Elsewhere", hardware: "example_npu_fp16", variants: ["default"] },
    },
  };
  assert.equal(pickLinkedVariant(withPresets, null, "ascend_910b", profiles, "core"), "default");
  assert.equal(pickLinkedVariant(withPresets, null, "ascend_910b", profiles, "anyVariant"), "ascend_bf16");
  assert.equal(pickLinkedVariant(withPresets, null, "ascend_910b", profiles, "elsewhere"), "ascend_bf16");
  assert.equal(pickLinkedVariant(withPresets, "ascend_bf16", "ascend_910b", profiles, "core"), "ascend_bf16");
});
