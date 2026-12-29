import assert from "node:assert/strict";
import { test } from "node:test";
import {
  listCompatibleHardware, nodeCountForSelectionChange, pickDefaultHardware, pickFittingVariant, pickLinkedVariant,
  presetVariantKey, resolveCommand, resolveOmniCommand, variantUnavailableReason,
} from "../src/lib/command-synthesis.js";
import { buildVariantRendering, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { matchingPresets, withPreset } from "../src/lib/recipe-presets.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { applyBuilderQueryUpdates, presetLinkQuery } from "../src/lib/selection-params.js";
import { detectPlaceholdersAll, pdHostEndpointError, substitute, substituteEnv } from "../src/lib/cluster-endpoints.js";
import { pdHostVariable } from "../src/lib/pd-instances.js";
import { placedAscendPdRecipe } from "./fixtures/pd-instance-placement.mjs";

test("a hardware-scoped link can pin the literal default checkpoint", () => {
  const params = new URLSearchParams("hardware=b200&variant=fp8");
  applyBuilderQueryUpdates(params, { variant: "default" }, "single_node_tp", "single_node_tp", true);
  assert.equal(params.get("variant"), "default");
  applyBuilderQueryUpdates(params, { variant: "default" });
  assert.equal(params.has("variant"), false);
});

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

test("placed workers share one address per physical host across instance, point and command changes", () => {
  const recipe = placedAscendPdRecipe();
  const query = new URLSearchParams(presetLinkQuery("ascend_pd", recipe.presets.ascend_pd));
  const render = () => resolveSelection(recipe, query, strategies, taxonomy).rendering;
  applyBuilderQueryUpdates(query, { prefill_instance: "2" });
  const { pd_placement, prefill, decode, router } = render();
  assert.equal(prefill.current_instance, 2);
  const keys = pd_placement.hosts.map(pdHostVariable);
  const commands = [prefill.command, decode.command, router.command, prefill.docker_command, router.dockerCommand];
  const detected = detectPlaceholdersAll(...commands, ...Object.values(prefill.env), ...Object.values(decode.env));
  assert.deepEqual(detected.map((p) => p.name).filter((k) => /^(?:HOST_|PREFILL_NODE_|DECODE_NODE_)/.test(k)), ["HOST_A3"]);
  const endpoints = { HOST_A3: "127.0.0.1", ROUTER_HOST: "127.0.0.1" };
  assert.equal(pdHostEndpointError(keys, endpoints), undefined);
  assert.equal(substituteEnv(prefill.env, endpoints).HCCL_IF_IP, endpoints.HOST_A3);
  assert.equal(substituteEnv(decode.env, endpoints).VLLM_HOST_IP, endpoints.HOST_A3);
  assert.equal(substitute('"${HOST_A3}" "$HOST_A3" $HOST_A3B', endpoints), '"127.0.0.1" "127.0.0.1" $HOST_A3B');
  assert.match(substitute(router.command, endpoints), /127\.0\.0\.1/);
  assert.match(substitute(prefill.docker_command, endpoints), /127\.0\.0\.1/);

  applyBuilderQueryUpdates(query, { point: "split" });
  assert.equal(query.has("prefill_instance"), false);
  const split = render();
  assert.equal(split.prefill.current_instance, 0);
  const splitKeys = split.pd_placement.hosts.map(pdHostVariable);
  assert.deepEqual(splitKeys, ["HOST_A3", "HOST_A3B"]);
  assert.equal(pdHostEndpointError(splitKeys, {}), undefined);
  assert.equal(pdHostEndpointError(splitKeys, { HOST_A3: "10.0.0.1", HOST_A3B: "10.0.0.2" }), undefined);
  for (const [a, b] of [["10.0.0.1", "10.0.0.1"], ["Worker", "worker."], ["::1", "0:0:0:0:0:0:0:1"]]) {
    assert.match(pdHostEndpointError(splitKeys, { HOST_A3: a, HOST_A3B: b }), /different worker addresses/);
  }
  for (const host of ["10.0.0.1:8081", "1.2.3.456", "host..example"]) {
    assert.match(pdHostEndpointError(splitKeys, { HOST_A3: host }), /hostname or IP/);
  }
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

const taxonomy = loadTaxonomy();
const strategies = loadStrategies();
const hardware = taxonomy.hardware_profiles;
const scoped = {
  hf_id: "example/Family",
  meta: {
    tasks: ["text"], hardware: { ascend_910b: "supported", ascend_950dt: "supported" },
    supported_variants: {
      h200: ["fp8"], b200: ["default", "fp8"], ascend_910b: ["int8"], ascend_950dt: ["default"],
    },
    default_variant: { b200: "fp8" },
  },
  model: { model_id: "example/Family", architecture: "dense" },
  variants: {
    default: { precision: "bf16", vram_minimum_gb: 32 },
    fp8: { precision: "fp8", model_id: "example/FP8", vram_minimum_gb: 16 },
    int8: { precision: "int8", model_id: "example/Int8", supported_hardware: ["ascend_910b"] },
    future: { precision: "bf16", model_id: "example/Future", vram_minimum_gb: 48 },
  },
  compatible_strategies: ["single_node_tp", "multi_node_tp"],
  presets: {
    generic: { hardware: "h200", default: true, args: ["--enforce-eager"] },
    original: { hardware: "b200", variants: ["default"], strategy: "multi_node_tp", select: { nodes: 4 } },
  },
  guide: "Unrelated example: vllm serve example/Future",
};
const select = (query, r = scoped) => resolveSelection(r, new URLSearchParams(query), strategies, taxonomy);

test("hardware lists narrow both core and overlay candidates without affecting unlisted hardware", () => {
  for (const [id, key] of [["h200", "fp8"], ["b200", "fp8"], ["ascend_910b", "int8"], ["ascend_950dt", "default"]]) {
    const result = select({ hardware: id });
    assert.equal(result.rendering.hardware, id);
    assert.equal(result.rendering.variant, key);
    assert.deepEqual(result.options.variants, scoped.meta.supported_variants[id]);
    assert.equal(pickFittingVariant(scoped, hardware[id], id), key);
    assert.equal(buildVariantRendering(scoped, "future", id, strategies, taxonomy), null);
  }
  assert.equal(select({}).rendering.variant, "fp8");
  assert.equal(select({ hardware: "b200", variant: "default" }).rendering.variant, "default");
  const legacy = structuredClone(scoped);
  delete legacy.meta.supported_variants;
  const query = { hardware: "h100", variant: "future" };
  assert.deepEqual(select(query).selection, select(query, legacy).selection);
  assert.deepEqual(select(query).rendering, select(query, legacy).rendering);
  assert.ok(!select(query).options.hardware.includes("h200"));
  assert.equal(select({ hardware: "h200", variant: "future" }, legacy).rendering.variant, "future");
  const future = scoped.variants.future;
  assert.ok(!listCompatibleHardware(hardware, future, scoped).includes("h200"));
  assert.notEqual(pickDefaultHardware(hardware, future, scoped), "h200");
  assert.ok(variantUnavailableReason(scoped, "fp8", "h200", { ...hardware.h200, requires_variant_opt_in: true }));
  assert.ok(variantUnavailableReason(scoped, "fp8", "h200", { ...hardware.h200, scalable: false, vram_gb: 8 }));
});

test("explicit variant and preset errors preserve the request and emit no commands or guide", () => {
  for (const [id, key, preset, code] of [
    ["h200", "default", "baseline", "unsupported_variant"],
    ["b200", "future", "original", "unsupported_variant"],
    ["ascend_950dt", "int8", "baseline", "unsupported_variant"],
    ["ascend_910b", "unknown", "baseline", "unsupported_variant"],
    ["b200", "fp8", "original", "unsupported_preset"],
    ["h200", "fp8", "removed", "unsupported_preset"],
  ]) {
    const result = select({ hardware: id, variant: key, preset, frontend: "python" });
    assert.equal(result.rendering, null);
    assert.equal(result.error.code, code);
    assert.deepEqual(result.error.supported_variants, scoped.meta.supported_variants[id]);
    assert.deepEqual(result.selection, { hardware: id, variant: key, preset, adjusted: [] });
    const md = selectionMarkdown(scoped, result, { strategies, taxonomy, urls: { page: "/example/Family" } });
    assert.ok(md.includes(code));
    assert.doesNotMatch(md, /vllm serve|docker |pip install|curl |## Guide/);
  }
  assert.throws(() => resolveCommand(scoped, "future", "single_node_tp", "h200", [], strategies, taxonomy), /not supported/);
  assert.throws(() => resolveOmniCommand(scoped, "future", null, hardware.h200, "h200"), /not supported/);
});

test("preset recommendations, variant-specific links and Baseline respect the hardware list", () => {
  const tuned = select({ hardware: "h200" }).rendering;
  assert.equal(tuned.variant, "fp8");
  assert.match(tuned.command, /--enforce-eager/);
  const baseline = select({ hardware: "h200", preset: "baseline" }).rendering;
  assert.equal(baseline.variant, "fp8");
  assert.doesNotMatch(baseline.command, /--enforce-eager/);
  for (const query of [{ preset: "original" }, { hardware: "b200", preset: "original", strategy: "multi_node_tp" }]) {
    const { rendering } = select(query);
    assert.equal(rendering.variant, "default");
    assert.equal(rendering.preset, "original");
    assert.equal(rendering.node_count, 4);
  }
  assert.deepEqual(matchingPresets(scoped, "h200", "single_node_tp", "future"), []);
  assert.equal(withPreset(scoped, "generic", "h200", "single_node_tp", { variantKey: "future" }), scoped);
  const pick = (variants) => presetVariantKey(scoped, { variants }, hardware.h200, "h200");
  assert.equal(pick(["future", "fp8"]), "fp8");
  assert.equal(pick(["future"]), null);
});

test("a preset link that omits variant=default survives the hardware recommendation with or without a list", () => {
  const legacy = structuredClone(scoped);
  delete legacy.meta.supported_variants;
  const query = presetLinkQuery("original", scoped.presets.original);
  assert.equal(new URLSearchParams(query).has("variant"), false);
  for (const recipe of [legacy, scoped]) {
    const { selection } = select(query, recipe);
    assert.equal(selection.variant, "default");
    assert.equal(selection.preset, "original");
    assert.equal(selection.strategy, "multi_node_tp");
    assert.equal(selection.nodes, 4);
  }
});

test("switching listed hardware preserves compatible KV offload and clears the previous preset", () => {
  const r = { ...scoped, kv_offload_support: { offloading_cpu: "verified" } };
  const params = new URLSearchParams("hardware=h200&variant=fp8&preset=generic&kv_offload=offloading_cpu");
  for (const id of ["h200", "b200", "h200"]) {
    if (params.get("hardware") !== id) {
      applyBuilderQueryUpdates(params, { hardware: id, preset: "", point: "" });
      assert.equal(params.has("preset"), false);
    }
    const { selection, rendering } = select(params, r);
    assert.equal(selection.hardware, id);
    assert.equal(selection.variant, "fp8");
    assert.equal(selection.kv_offload, "offloading_cpu");
    assert.match(rendering.command, /OffloadingConnector/);
  }
});

test("a preset cannot force a single node against strategy or memory constraints", () => {
  for (const constraint of ["unsupported", "memory", "gpu floor"]) {
    const r = structuredClone(scoped);
    r.presets.tuned = { hardware: "h200", strategy: "single_node_tp", args: ["--enforce-eager"] };
    delete r.presets.generic;
    if (constraint === "unsupported") r.strategy_hardware = { single_node_tp: { h200: "unsupported" } };
    if (constraint === "memory") r.variants.fp8.vram_minimum_gb = 1700;
    if (constraint === "gpu floor") r.strategy_min_gpus = { single_node_tp: 16 };
    const query = { hardware: "h200", variant: "fp8", preset: "tuned" };
    const { selection, rendering } = select(query, r);
    assert.equal(selection.strategy, "multi_node_tp", constraint);
    assert.equal(selection.nodes, 2);
    assert.equal(selection.preset, null);
    assert.ok(selection.adjusted.some((a) => a.param === "preset" && a.requested === "tuned"));
    assert.doesNotMatch(rendering.head_command, /--enforce-eager/);

    // The old, unlisted path already enforces the same hardware constraints.
    delete r.meta.supported_variants;
    const legacy = select(query, r);
    assert.deepEqual(legacy.rendering, rendering);
    assert.deepEqual(legacy.selection.adjusted, []);
  }
});

test("a multi-node preset cannot shrink below the strategy's GPU floor", () => {
  const r = structuredClone(scoped);
  r.strategy_min_gpus = { multi_node_tp: 32 };
  r.presets.original.select.nodes = 2;
  const { selection, rendering } = select({ preset: "original" }, r);
  assert.equal(selection.preset, "original");
  assert.equal(selection.nodes, 4);
  assert.equal(rendering.node_count, 4);
});

test("explicit strategy and node choices win over a conflicting preset", () => {
  for (const change of [{ strategy: "single_node_tp" }, { nodes: "1" }]) {
    const { selection } = select({ hardware: "b200", preset: "original", ...change });
    assert.equal(selection.strategy, "single_node_tp");
    assert.equal(selection.nodes, 1);
    assert.equal(selection.preset, null);
    assert.ok(selection.adjusted.some((a) => a.param === "preset" && a.requested === "original"));
  }
});

test("unlisted profiles keep legacy fallback for stale variants and presets", () => {
  const legacy = structuredClone(scoped);
  delete legacy.meta.supported_variants;
  for (const hardware of ["h100", "h200"]) {
    const query = { hardware, variant: "missing", preset: "missing" };
    const old = select(query, legacy);
    assert.equal(old.selection.variant, "default");
    assert.ok(old.rendering);
    if (hardware === "h100") {
      const unlisted = select(query);
      assert.deepEqual(unlisted.selection, old.selection);
      assert.deepEqual(unlisted.rendering, old.rendering);
    } else assert.equal(select(query).error.code, "unsupported_variant");
  }
});

test("a scoped hardware recommendation and its KV alternatives respect strategy exclusions", () => {
  const recipe = { ...scoped, strategy_hardware: { single_node_tp: { h200: "unsupported" } } };
  const { recommended, alternatives } = buildVariantRendering(recipe, "default", "h200", strategies, taxonomy, true);
  assert.equal(recommended.strategy, "multi_node_tp");
  assert.equal(recommended.node_count, 2);
  assert.ok(alternatives.kv_store_distributed_mooncake);
  for (const alternative of Object.values(alternatives)) {
    assert.equal(alternative.serving_strategy, "multi_node_tp");
    assert.equal(alternative.node_count, 2);
  }
});

test("switching to a variant that cannot fit single-node bumps node count to match reload", () => {
  const r = {
    meta: { hardware: { h200: "verified", ascend_910b: "supported" } },
    compatible_strategies: ["single_node_tp", "multi_node_tp"],
    variants: {
      default: { precision: "fp8", vram_minimum_gb: 805 },
      ascend_w8a8: { precision: "int8", vram_minimum_gb: 834, supported_hardware: ["ascend_910b"] },
    },
  };
  const ascendProfile = taxonomy.hardware_profiles.ascend_910b;
  const bumped = nodeCountForSelectionChange(
    r, strategies, ascendProfile, r.variants.ascend_w8a8, "ascend_910b", 1,
  );
  const reloaded = resolveSelection(
    r, new URLSearchParams({ variant: "ascend_w8a8", hardware: "ascend_910b" }), strategies, taxonomy,
  );
  assert.equal(bumped, 2);
  assert.equal(bumped, reloaded.selection.nodes);

  // Staying on a compatible single-node variant keeps nodeCount unchanged.
  assert.equal(
    nodeCountForSelectionChange(r, strategies, taxonomy.hardware_profiles.h200, r.variants.default, "h200", 1),
    null,
  );

  // Switching to non-scalable hardware unbumps multi-node back to 1.
  assert.equal(
    nodeCountForSelectionChange(r, strategies, { ...ascendProfile, scalable: false }, r.variants.ascend_w8a8, "ascend_910b", 2),
    1,
  );
});
