// Generic variants the assembler derives for recipes an overlay source owns
// (src/lib/derive-hardware.js): what carries over, what stays on the
// platform, and the self-check that keeps the platform's renderings unchanged.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import { AscendMountConflictError } from "../src/lib/ascend-docker.js";
import { contentDir, loadProvenance } from "../src/lib/content-root.js";
import { deriveGenericVariants, derivationChanges } from "../src/lib/derive-hardware.js";
import { buildVariantRendering, resolveSelection } from "../src/lib/recipe-render.js";
import { hiddenTwinVariants, variantDisplay, recipeCoverage, recipeDerivation } from "../src/lib/recipe-coverage.js";
import { variantRunsOnHardware } from "../src/lib/command-synthesis.js";

const dir = contentDir();
const load = (f) => yaml.load(fs.readFileSync(f, "utf8"));
const taxonomy = load(path.join(dir, "taxonomy.yaml"));
const strategies = Object.fromEntries(
  ["strategies", "kv_store"].flatMap((d) => fs.readdirSync(path.join(dir, d))
    .filter((f) => f.endsWith(".yaml"))
    .map((f) => { const s = load(path.join(dir, d, f)); return [s.name, s]; })),
);
const hw = taxonomy.hardware_profiles;
const opts = { brands: ["Huawei"], source: "vllm-ascend", taxonomy };

const ascendRecipe = (over = {}) => ({
  meta: { title: "M", tasks: ["text"], hardware: { ascend_910c: "verified" } },
  model: {
    model_id: "org/m", architecture: "dense", parameter_count: "1B", context_length: 4096,
    base_args: ["--runner", "pooling"],
    base_env: { PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True" },
    docker_image: "quay.io/ascend/vllm-ascend:v1",
    install: { docker: { command: "docker pull quay.io/ascend/vllm-ascend:v1" }, pip: false },
  },
  dependencies: [{ note: "platform step", command: "echo platform" }],
  variants: {
    default: {
      precision: "bf16", vram_minimum_gb: 3, label: "BF16 (Ascend)", hub: "modelscope",
      supported_hardware: ["ascend_910c"],
      extra_env: { HCCL_BUFFSIZE: "1024" },
      hardware_overrides: { ascend_910c: { extra_args: ["--dtype", "bfloat16"] } },
    },
    w8a8: { model_id: "Eco-Tech/m-w8a8", precision: "int8", vram_minimum_gb: 2, supported_hardware: ["ascend_910c"] },
  },
  compatible_strategies: ["single_node_tp", "pd_cluster"],
  ...over,
});

test("a variant serving the page's checkpoint gets a generic sibling with vLLM's defaults", () => {
  const { recipe, derived } = deriveGenericVariants(ascendRecipe(), "org/m", opts);
  assert.deepEqual(derived.variants, { default_generic: "default" });
  assert.deepEqual(derived.brands.sort(), ["AMD", "NVIDIA"]);
  const g = recipe.variants.default_generic;
  assert.ok(g.supported_hardware.includes("h200") && g.supported_hardware.includes("mi355x"));
  assert.ok(!g.supported_hardware.some((id) => hw[id].brand === "Huawei"));
  assert.equal(g.hub, undefined);                      // HF, the page's own hub
  assert.equal(g.extra_env, undefined);                // platform tuning stays
  assert.equal(g.hardware_overrides, undefined);
  assert.deepEqual(g.remove_env, ["PYTORCH_NPU_ALLOC_CONF"]);
  assert.deepEqual(g.install, { pip: {}, docker: {} });
  assert.equal(g.docker_image, "vllm/vllm-openai:latest");
  assert.equal(recipe.variants.w8a8_generic, undefined); // another checkpoint
  assert.equal(g.label, undefined);                    // the pill reads as its precision
  assert.equal(Object.keys(recipe.variants)[0], "default_generic"); // listed first
  assert.deepEqual(recipe.dependencies[0].brand, "Huawei");
  assert.deepEqual(recipe.strategy_hardware.pd_cluster, { nvidia: "unsupported", amd: "unsupported" });
  assert.equal(recipe.strategy_hardware.single_node_tp, undefined);

  const h200 = buildVariantRendering({ ...recipe, hf_id: "org/m" }, "default_generic", "h200", strategies, taxonomy);
  const r = h200.recommended;
  assert.deepEqual(r.env, {});
  assert.equal(r.docker_image, "vllm/vllm-openai:latest");
  assert.match(r.command, /^vllm serve org\/m \\\n {2}--runner pooling/);
  assert.doesNotMatch(r.command, /bfloat16/);
});

test("an Ascend variant list leaves derived NVIDIA and AMD variants available", () => {
  const source = ascendRecipe();
  source.meta.supported_variants = { ascend_910c: ["w8a8"] };
  const { recipe } = deriveGenericVariants(source, "org/m", opts);
  const select = (params) => resolveSelection({ ...recipe, hf_id: "org/m" }, new URLSearchParams(params), strategies, taxonomy);
  for (const hardware of ["h200", "mi355x"]) {
    const { rendering } = select({ hardware });
    assert.equal(rendering.hardware, hardware);
    assert.equal(rendering.variant, "default_generic");
  }
  assert.equal(select({ hardware: "ascend_910c" }).rendering.variant, "w8a8");
  const invalid = select({ hardware: "ascend_910c", variant: "default_generic" });
  assert.equal(invalid.error.code, "unsupported_variant");
  assert.equal(invalid.rendering, null);
});

test("no sibling for another checkpoint or for args naming a file on the platform's image", () => {
  const only = (variants) => ascendRecipe({ variants });
  assert.equal(deriveGenericVariants(only({ q: { model_id: "Eco-Tech/m-w8a8", precision: "int8", vram_minimum_gb: 2, supported_hardware: ["ascend_910c"] } }), "org/m", opts), null);
  assert.equal(deriveGenericVariants(only({ default: { precision: "bf16", vram_minimum_gb: 3, supported_hardware: ["ascend_910c"], extra_args: ["--chat-template", "/vllm-workspace/t.jinja"] } }), "org/m", opts), null);
});

test("a brand-keyed image pin keeps those brands on the platform's image: no sibling there", () => {
  const { recipe } = deriveGenericVariants(ascendRecipe({ model: { ...ascendRecipe().model, docker_image: { amd: "x/rocm:1" } } }), "org/m", opts);
  const g = recipe.variants.default_generic;
  assert.ok(!g.supported_hardware.some((id) => hw[id].brand === "AMD"));
  assert.equal(g.docker_image, undefined);
});

test("the self-check: derivation leaves every Ascend rendering as it was, and catches a change", () => {
  const before = ascendRecipe();
  const { recipe: after } = deriveGenericVariants(before, "org/m", opts);
  const check = { brands: ["Huawei"], taxonomy, strategies };
  assert.deepEqual(derivationChanges(before, after, "org/m", check), []);
  const tampered = structuredClone(after);
  tampered.model.base_env.PYTORCH_NPU_ALLOC_CONF = "other";
  assert.ok(derivationChanges(before, tampered, "org/m", check).some((c) => c.startsWith("ascend_910c × default")));
});

test("the derivation check rejects matching Ascend mount conflicts on both sides", () => {
  const before = ascendRecipe();
  before.variants.default.hardware_overrides.ascend_910c.docker_volumes = ["/var/log/npu", "/usr/slog"];
  const { recipe: after } = deriveGenericVariants(before, "org/m", opts);
  assert.throws(() => derivationChanges(before, after, "org/m", { ...opts, strategies }),
    (e) => e instanceof AscendMountConflictError && /org\/m.*ascend_910c.*conflicting .*mounts for \/usr\/slog/i.test(e.message));
});

test("assembled content: derived recipes are recorded, and their NVIDIA renderings carry no platform env", () => {
  const prov = loadProvenance();
  const derived = Object.entries(prov).filter(([, p]) => p.derived);
  for (const [hfId, p] of derived) {
    assert.equal(p.role, "overlay", hfId);
    const r = { ...load(path.join(dir, "models", `${hfId}.yaml`)), hf_id: hfId, source: p };
    assert.ok(recipeDerivation(r), hfId);
    assert.ok(!recipeCoverage(r, taxonomy)?.missing_brands.includes("NVIDIA"), hfId);
    for (const genKey of Object.keys(p.derived.variants)) {
      const out = buildVariantRendering(r, genKey, "h200", strategies, taxonomy)?.recommended;
      assert.ok(out, `${hfId} ${genKey} renders on h200`);
      assert.ok(!Object.keys(out.env || {}).some((k) => /^(HCCL_|ASCEND_|PYTORCH_NPU_)/.test(k)), `${hfId}: ${Object.keys(out.env)}`);
      assert.doesNotMatch(out.docker_image || "", /ascend/, hfId);
    }
  }
});

test("meta.generic_variants: false opts out: no siblings, so the page keeps the not-covered note", () => {
  const r = ascendRecipe({ meta: { ...ascendRecipe().meta, generic_variants: false } });
  assert.equal(deriveGenericVariants(r, "org/m", opts), null);
  const c = recipeCoverage({ ...r, hf_id: "org/m", source: { role: "overlay", repo: "vllm-project/vllm-ascend" } }, taxonomy);
  assert.ok(c.missing_brands.includes("NVIDIA"));
});

test("an omni recipe gets no siblings: the stock install lacks vLLM-Omni", () => {
  const r = ascendRecipe({ meta: { ...ascendRecipe().meta, tasks: ["omni"] } });
  assert.equal(deriveGenericVariants(r, "org/m", opts), null);
});

test("the Variant row shows one pill per checkpoint: the generic one on NVIDIA/AMD, the source on the platform", () => {
  const { recipe, derived } = deriveGenericVariants(ascendRecipe(), "org/m", opts);
  const r = { ...recipe, source: { repo: "vllm-project/vllm-ascend", source: "vllm-ascend", role: "overlay", derived } };
  const hidden = (id) => [...hiddenTwinVariants(r, (v) => variantRunsOnHardware(hw[id], v, id))].sort();
  assert.deepEqual(hidden("h200"), ["default"]);
  assert.deepEqual(hidden("mi355x"), ["default"]);
  assert.deepEqual(hidden("ascend_910c"), ["default_generic"]);
  assert.equal(hiddenTwinVariants(ascendRecipe(), () => true).size, 0); // not derived: nothing hidden
  // The pill reads the same whichever of the pair is behind it.
  const shown = variantDisplay(r, "default");
  assert.deepEqual(variantDisplay(r, "default_generic"), shown);
  assert.equal(shown.label, "bf16");
  assert.match(shown.description, /^BF16 weights\. On Huawei hardware this runs the vllm-ascend recipe's configuration; on NVIDIA and AMD it runs with vLLM's defaults/);
  assert.deepEqual(variantDisplay(r, "w8a8"), { label: r.variants.w8a8.label || "int8", description: r.variants.w8a8.description });
});
