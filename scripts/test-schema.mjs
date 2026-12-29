import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import Ajv from "ajv";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { contentDir } from "../src/lib/content-root.js";

// Reads the assembled tree (every source): run build-recipes-api first.
const dir = contentDir();
const load = (f) => yaml.load(fs.readFileSync(f, "utf8"));
const taxonomy = load(path.join(dir, "taxonomy.yaml"));
const strategies = Object.fromEntries(
  ["strategies", "kv_store"].flatMap((d) => fs.readdirSync(path.join(dir, d))
    .filter((f) => f.endsWith(".yaml"))
    .map((f) => { const s = load(path.join(dir, d, f)); return [s.name, s]; })),
);
const validate = new Ajv({ allErrors: true, strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));

// js-yaml parses YYYY-MM-DD as Date; the build normalizes the same way.
const normalize = (v) => (v instanceof Date ? v.toISOString().slice(0, 10)
  : Array.isArray(v) ? v.map(normalize)
  : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, normalize(x)])) : v);

function yamlFiles(d) {
  return fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => {
    const full = path.join(d, e.name);
    return e.isDirectory() ? yamlFiles(full) : /\.ya?ml$/.test(e.name) ? [full] : [];
  });
}

const recipes = yamlFiles(path.join(dir, "models")).map((f) => ({ f, r: normalize(load(f)) }));
// Mutations start from a fixed fixture (the starter template), not a catalog
// recipe that a source update could rename or remove.
const fixture = normalize(load(new URL("../templates/recipe.yaml", import.meta.url).pathname));
const errorsFor = (mutate) => {
  const r = structuredClone(fixture);
  mutate(r);
  return validate(r) ? [] : validate.errors;
};

test("every recipe matches the schema", () => {
  for (const { f, r } of recipes) assert.ok(validate(r), `${f}: ${JSON.stringify(validate.errors?.slice(0, 3))}`);
});

test("templates match the schema", () => {
  const tdir = new URL("../templates", import.meta.url).pathname;
  for (const f of yamlFiles(tdir)) assert.ok(validate(normalize(load(f))), `${f}: ${JSON.stringify(validate.errors?.slice(0, 3))}`);
});

test("misspelled keys are rejected", () => {
  assert.ok(errorsFor((r) => { r.compatible_stratgies = r.compatible_strategies; delete r.compatible_strategies; }).length);
  assert.ok(errorsFor((r) => { r.variants.default.extra_arg = ["--x"]; }).length);
  assert.ok(errorsFor((r) => { r.features.tool_calling.arg = ["--x"]; }).length);
});

test("hub is a known variant-level value", () => {
  assert.deepEqual(errorsFor((r) => { r.variants.default.hub = "modelscope"; }), []);
  assert.ok(errorsFor((r) => { r.variants.default.hub = "unknown"; }).length);
  assert.ok(errorsFor((r) => { r.model.hub = "modelscope"; }).length);
});

test("remove_env takes a list of environment variable names at each override layer", () => {
  const delta = { remove_env: ["VLLM_SSM_CONV_STATE_LAYOUT", "_MixedCase2"] };
  const layer = { ...delta, hardware_overrides: { ascend_910b: delta } };
  assert.deepEqual(errorsFor((r) => {
    Object.assign(r.variants.default, layer);
    r.hardware_overrides = layer.hardware_overrides;
    r.strategy_overrides.pd_cluster = { ...layer, prefill: layer };
    const point = { label: "Small", ...delta, roles: { decode: { ...delta, instances: [delta] } } };
    r.presets = { tuned: { ...point, hardware: "h200", strategy: "pd_cluster", points: { small: point } } };
  }), []);
  for (const invalid of ["KEY", { KEY: true }, [42], ["1BAD"], ["KEY=value"], [""]]) {
    const errors = errorsFor((r) => { r.variants.default.hardware_overrides = { ascend_910b: { remove_env: invalid } }; });
    assert.ok(errors.length, JSON.stringify(invalid));
  }
});

test("hardware_overrides accepts remove_env only for exact Huawei profiles", () => {
  const delta = { remove_env: ["SHARED"] };
  const profiles = Object.entries(taxonomy.hardware_profiles);
  const huaweiIds = profiles.filter(([, p]) => p.brand === "Huawei").map(([id]) => id);
  assert.ok(huaweiIds.includes("ascend_910b"));
  const otherIds = profiles.filter(([, p]) => p.brand !== "Huawei").map(([id]) => id);
  const families = ["arch:sm90", "npu", "huawei", "default"];
  const on = (keys, block) => Object.fromEntries(keys.map((key) => [key, block]));
  for (const [setOverrides, acceptsFamily] of [
    [(r, map) => { r.hardware_overrides = map; }, true],
    [(r, map) => { r.variants.default.hardware_overrides = map; }, true],
    [(r, map) => { r.strategy_overrides.pd_cluster = { hardware_overrides: map }; }, true],
    [(r, map) => { r.strategy_overrides.pd_cluster = { prefill: { hardware_overrides: map } }; }, false],
  ]) {
    assert.deepEqual(errorsFor((r) => setOverrides(r, on(huaweiIds, delta))), []);
    const rejected = [...otherIds, ...families];
    const errors = errorsFor((r) => setOverrides(r, on(rejected, delta)));
    for (const key of rejected) {
      assert.ok(errors.some((e) => e.instancePath.endsWith(`/${key}/remove_env`)), key);
    }
    const envKeys = acceptsFamily ? rejected : otherIds;
    assert.deepEqual(errorsFor((r) => setOverrides(r, on(envKeys, { extra_env: { SETTING: 1 } }))), []);
  }
});

test("features and modes accept env and reject remove_env at both scopes", () => {
  const setLayers = (r, delta) => {
    const layer = { ...delta, hardware_overrides: { ascend_910b: delta } };
    Object.assign(r.features.tool_calling, layer, { modes: { on: layer } });
  };
  assert.deepEqual(errorsFor((r) => setLayers(r, { env: { SETTING: 1 } })), []);
  const errors = errorsFor((r) => setLayers(r, { remove_env: ["SETTING"] }));
  for (const path of ["", "/hardware_overrides/ascend_910b", "/modes/on", "/modes/on/hardware_overrides/ascend_910b"]) {
    assert.ok(errors.some((e) => e.instancePath === `/features/tool_calling${path}` && e.params.additionalProperty === "remove_env"));
  }
});

test("vocabulary and status values are checked", () => {
  assert.ok(errorsFor((r) => { r.variants.default.supported_frontends = ["go"]; }).length);
  assert.ok(errorsFor((r) => { r.meta.hardware.h999 = "verified"; }).length);
  assert.ok(errorsFor((r) => { r.meta.hardware.h200 = "unverified"; }).length);
  assert.ok(errorsFor((r) => { r.compatible_strategies = ["single_node_tpp"]; }).length);
  assert.ok(errorsFor((r) => { r.hardware_overrides.dgx_spark_gb10 = "verified"; }).length);
  assert.deepEqual(errorsFor((r) => { r.meta.hardware.dgx_spark_gb10 = "supported"; }), []);
});

test("meta.supported_variants maps exact hardware ids to non-empty lists of distinct variant keys", () => {
  const errors = (map) => errorsFor((r) => { r.meta.supported_variants = map; });
  assert.deepEqual(errors({ h200: ["default", "fp8"], ascend_910c: ["default"] }), []);
  assert.ok(errors({}).length);
  for (const key of ["h999", "default", "hopper", "nvidia", "arch:sm90", "npu"]) {
    assert.ok(errors({ [key]: ["default"] }).length, key);
  }
  for (const value of ["default", [], [""], [1], ["default", "default"]]) {
    assert.ok(errors({ h200: value }).length, JSON.stringify(value));
  }
});

test("build rejects inconsistent variant feature and frontend references", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-variant-validation-"));
  try {
    const input = path.join(tmp, "content");
    fs.mkdirSync(path.join(input, "models/TODO-org"), { recursive: true });
    for (const name of ["taxonomy.yaml", "platforms.yaml", "strategies", "kv_store"]) {
      fs.cpSync(path.join(dir, name), path.join(input, name), { recursive: true });
    }
    const build = (extra, modeVariants) => {
      const r = structuredClone(fixture);
      r.model.default_frontend = "python";
      r.model.rust_frontend = "unsupported";
      r.features = { reasoning: { description: "Reasoning", modes: { on: { args: ["--reasoning-parser", "example"], variants: modeVariants } } } };
      r.variants.local = { ...r.variants.default, supported_features: [], supported_frontends: ["python"], ...extra };
      fs.writeFileSync(path.join(input, "models/TODO-org/TODO-repo.yaml"), yaml.dump(r));
      return spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], {
        env: { ...process.env, RECIPES_CONTENT_DIR: input, RECIPES_PUBLIC_DIR: path.join(tmp, "public") },
        encoding: "utf8",
      });
    };
    for (const [extra, field] of [
      [{ supported_features: ["reasonin"] }, "supported_features"],
      [{ supported_frontends: ["rust"] }, "supported_frontends"],
      [{ default_modes: { reasoning: "on" } }, "default_modes.reasoning"],
    ]) {
      const result = build(extra);
      assert.notEqual(result.status, 0);
      assert.ok(result.stderr.includes(`variants.local.${field}`), result.stderr);
    }
    for (const [extra, modes] of [[{}, ["default"]], [{ supported_features: undefined }, undefined]]) {
      const result = build(extra, modes);
      assert.equal(result.status, 0, result.stderr);
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

// Reference fields name another object in the recipe (a feature, a variant, a
// platform, a strategy) and every one of them is a lookup that misses
// silently: no schema violation, no renderer error, just a page that quietly
// differs from what the author wrote. Run the real build — a validator that
// only exists in the test proves nothing.
test("the build rejects a reference that names nothing", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-refs-"));
  const content = path.join(tmpDir, "content");
  fs.mkdirSync(path.join(content, "models/example"), { recursive: true });
  for (const name of ["taxonomy.yaml", "platforms.yaml", "strategies", "kv_store"]) {
    fs.cpSync(path.join(contentDir(), name), path.join(content, name), { recursive: true });
  }
  // `meta` holds the meta-scoped references, `top` the recipe-level ones.
  const recipe = (meta = "", top = "") => `meta:
  title: "Probe"
  slug: "probe"
  provider: "Example"
  description: "Fixture."
  date_added: 2026-01-01
  date_updated: 2026-01-01
  tasks: [text]
${meta}
model:
  model_id: "example/probe"
  min_vllm_version: "0.30.0"
  architecture: dense
  parameter_count: "8B"
  active_parameters: "8B"
  context_length: 8192
${top}
features:
  tool_calling:
    description: "Tool calling."
    args: ["--enable-auto-tool-choice"]
variants:
  default: { precision: bf16, vram_minimum_gb: 20 }
compatible_strategies: [single_node_tp]
guide: |
  ## Overview
  Fixture.
`;
  const file = path.join(content, "models/example/Probe.yaml");
  const build = (meta, top) => {
    fs.writeFileSync(file, recipe(meta, top));
    return spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], {
      cwd: path.resolve(import.meta.dirname, ".."),
      env: { ...process.env, RECIPES_CONTENT_DIR: content, RECIPES_PUBLIC_DIR: path.join(tmpDir, "public") },
      encoding: "utf8",
    });
  };
  try {
    // The bare fixture is valid, so every failure below is the mutation's.
    const clean = build();
    assert.equal(clean.status, 0, clean.stderr);
    assert.match(clean.stdout, /✓ JSON API: 1 models/);

    // [field, meta-level addition, recipe-level addition, the message to expect]
    const cases = [
      ["meta.platforms", "  platforms: [modall]", "", /meta\.platforms: unknown platform "modall"/],
      // An object entry names its platform through `id`; a typo there is the
      // same silent drop as one in a bare string.
      ["meta.platforms.id", '  platforms: [{ id: sagemakerr, blurb: "x" }]', "", /meta\.platforms: unknown platform "sagemakerr"/],
      ["opt_in_features", "", "opt_in_features: [tool_callingg]", /opt_in_features: no feature "tool_callingg"/],
      ["hardware_opt_in_features", "", "hardware_opt_in_features: { h200: [no_such_feature] }", /hardware_opt_in_features\.h200: no feature "no_such_feature"/],
      ["meta.default_variant", "  default_variant: { h200: typo_variant }", "", /meta\.default_variant\.h200: no variant "typo_variant"/],
      ["default_strategy", "", "default_strategy: multi_node_dep", /default_strategy: "multi_node_dep" is not offered/],
    ];
    for (const [field, meta, top, message] of cases) {
      const run = build(meta, top);
      assert.equal(run.status, 1, `${field}: expected a build failure`);
      assert.match(run.stderr, /Unresolvable references/, `${field}: wrong error class`);
      assert.match(run.stderr, message, `${field}: wrong message`);
    }

    // A reference that does resolve stays green: a catalog platform id, a
    // feature and variant that exist, and a strategy the recipe offers.
    const ok = build(
      '  platforms: [modal]\n  default_variant: { h200: default }',
      "opt_in_features: [tool_calling]\ndefault_strategy: single_node_tp",
    );
    assert.equal(ok.status, 0, ok.stderr);

    // `platforms.yaml` carries no schema of its own, so a blank list item
    // (`- null`) reaches the id collection as null. It names no platform, so it
    // contributes none — but it must not take the build down on `.id`.
    const platformsFile = path.join(content, "platforms.yaml");
    const original = fs.readFileSync(platformsFile, "utf8");
    fs.writeFileSync(platformsFile, `${original}\n  - null\n`);
    try {
      const blank = build();
      assert.equal(blank.status, 0, blank.stderr);
      // Two real platforms remain; the blank entry is not counted as a third.
      assert.match(blank.stdout, /2 platforms/);
    } finally {
      fs.writeFileSync(platformsFile, original);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("platform images and exact Docker versions", () => {
  const set = (r, version) => {
    r.variants.default.hardware_overrides = { ppu: { docker_image: "example/ppu:tag", install: { docker: { vllm_version: version } } } };
  };
  assert.deepEqual(errorsFor((r) => set(r, "0.32.0")), []);
  assert.ok(errorsFor((r) => set(r, "0.32.0+")).length);
  assert.ok(errorsFor((r) => { r.variants.default.docker_image = { ppu: "example/ppu:tag" }; }).length);
  assert.ok(errorsFor((r) => { r.model.docker_image = { ppu: "example/ppu:tag" }; }).length);
});

test("Docker build versions require an image in the same hardware override", () => {
  for (const [hardware, inherited] of [["m890", { ppu: { docker_image: "example/ppu:tag" } }], ["vr200", {}]]) {
    const errors = (docker, image) => errorsFor((r) => {
      r.variants.default.hardware_overrides = {
        ...inherited,
        [hardware]: { install: { docker }, ...(image !== undefined && { docker_image: image }) },
      };
    });
    const docker = { vllm_version: "0.32.0" };
    assert.ok(errors(docker).some((e) => e.keyword === "required" && e.params.missingProperty === "docker_image"));
    assert.ok(errors(docker, "").some((e) => e.keyword === "minLength"));
    assert.deepEqual(errors(docker, "example/platform:tag"), []);
    assert.deepEqual(errors({ note: "Use the platform image." }), []);
    assert.deepEqual(errors(false), []);
  }
});

test("the build reports hardware declarations no variant can honour", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-claims-"));
  const content = path.join(dir, "content");
  fs.mkdirSync(path.join(content, "models/example"), { recursive: true });
  for (const name of ["taxonomy.yaml", "platforms.yaml", "strategies", "kv_store"]) {
    fs.cpSync(path.join(contentDir(), name), path.join(content, name), { recursive: true });
  }
  // `hardware` is the meta-level map, `variant` the variant body.
  const recipe = (hardware, variant = "    precision: bf16\n    vram_minimum_gb: 20") => `meta:
  title: "Probe"
  slug: "probe"
  provider: "Example"
  description: "Fixture."
  date_added: 2026-01-01
  date_updated: 2026-01-01
  tasks: [text]
  hardware: ${hardware}
model:
  model_id: "example/probe"
  min_vllm_version: "0.30.0"
  architecture: dense
  parameter_count: "8B"
  active_parameters: "8B"
  context_length: 8192
variants:
  default:
${variant}
compatible_strategies: [single_node_tp]
guide: |
  ## Overview
  Fixture.
`;
  const file = path.join(content, "models/example/Probe.yaml");
  const build = (hardware, variant) => {
    fs.writeFileSync(file, recipe(hardware, variant));
    return spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], {
      cwd: path.resolve(import.meta.dirname, ".."),
      env: { ...process.env, RECIPES_CONTENT_DIR: content, RECIPES_PUBLIC_DIR: path.join(dir, "public") },
      encoding: "utf8",
    });
  };
  try {
    // A claim the only variant backs: no warning, and the build is green.
    const clean = build("{ h200: verified }");
    assert.equal(clean.status, 0, clean.stderr);
    assert.match(clean.stdout, /✓ JSON API: 1 models/);
    assert.doesNotMatch(clean.stderr, /no variant runs there|never read/);

    // `gb200` claimed verified while the only variant's allowlist excludes it.
    // The build still succeeds — the stale claim is upstream content.
    const orphan = build("{ h200: verified, gb200: verified }", "    precision: bf16\n    vram_minimum_gb: 20\n    supported_hardware: [h200]");
    assert.equal(orphan.status, 0, orphan.stderr);
    assert.match(orphan.stderr, /meta\.hardware\.gb200: declared verified, but no variant runs there/);
    // The message names the rule, so the reader knows whether to widen the
    // allowlist or drop the claim.
    assert.match(orphan.stderr, /supported_hardware is h200/);
    // h200 itself is backed, so it stays quiet: the check is per pair.
    assert.doesNotMatch(orphan.stderr, /meta\.hardware\.h200/);

    // A variant override keyed on a GPU the variant excludes is never read.
    const dead = build(
      "{ h200: verified }",
      "    precision: bf16\n    vram_minimum_gb: 20\n    supported_hardware: [h200]\n    hardware_overrides:\n      gb200:\n        extra_args: [\"--max-num-seqs\", \"1\"]",
    );
    assert.equal(dead.status, 0, dead.stderr);
    assert.match(dead.stderr, /variants\.default\.hardware_overrides\.gb200: never read/);

    // Vram that can't fit a non-scalable profile is the third way a claim goes
    // unbacked; say so by name rather than repeating the allowlist message.
    const big = build("{ rtx_pro_6000: supported }", "    precision: bf16\n    vram_minimum_gb: 500");
    assert.equal(big.status, 0, big.stderr);
    assert.match(big.stderr, /meta\.hardware\.rtx_pro_6000: declared supported, but no variant runs there/);
    assert.match(big.stderr, /do not fit single-node/);

    // The budget the message quotes must be the one the fit check used. An
    // exact-GPU `hardware_overrides.<gpu>.vram_minimum_gb` replaces the
    // variant's top-level value, so quoting the latter names a number that was
    // never compared against the node.
    const overridden = build(
      "{ rtx_pro_6000: supported }",
      "    precision: bf16\n    vram_minimum_gb: 20\n    hardware_overrides:\n      rtx_pro_6000:\n        vram_minimum_gb: 500",
    );
    assert.equal(overridden.status, 0, overridden.stderr);
    assert.match(overridden.stderr, /meta\.hardware\.rtx_pro_6000: declared supported, but no variant runs there/);
    assert.match(overridden.stderr, /do not fit single-node on rtx_pro_6000 \(500 GB\)/);
    // …and the top-level 20 GB, which does fit, must not be what is reported.
    assert.doesNotMatch(overridden.stderr, /\(20 GB\)/);

    // An opt-in profile excludes a variant that declares no allowlist at all;
    // the fix is to name the GPU, not to add VRAM.
    const optIn = build("{ apple_32gb: supported }", "    precision: bf16\n    vram_minimum_gb: 20");
    assert.equal(optIn.status, 0, optIn.stderr);
    assert.match(optIn.stderr, /meta\.hardware\.apple_32gb: declared supported, but no variant runs there/);
    assert.match(optIn.stderr, /apple_32gb requires an explicit supported_hardware entry/);
    assert.doesNotMatch(optIn.stderr, /do not fit single-node/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
