import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import yaml from "js-yaml";
import Ajv from "ajv";
import {
  buildDockerArgv,
  buildDockerRun,
  computeDockerMeta,
  isKvOffloadBrandSupported,
  isPipInstallAvailable,
  isVariantHardwareSupported,
  listCompatibleHardware,
} from "../src/lib/command-synthesis.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { defaultFeaturesFor, renderCommand, resolveSelection, synthesizeInstall } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";

const load = (file) => yaml.load(fs.readFileSync(file, "utf8"));
const taxonomy = load("taxonomy.yaml");
const strategies = Object.fromEntries(["strategies", "kv_store"].flatMap((dir) =>
  fs.readdirSync(dir).filter((file) => file.endsWith(".yaml")).map((file) => {
    const strategy = load(path.join(dir, file));
    return [strategy.name, strategy];
  })));
const profile = taxonomy.hardware_profiles.bw1100;
const image = "registry.example/hcu@sha256:test";
const variant = (overrides = {}) => ({ hardware_overrides: { bw1100: { docker_image: image, docker_entrypoint: "vllm", docker_serve_command: "serve", ...overrides } } });
const metaFor = (v = variant(), recipe = { model: {} }) => computeDockerMeta(recipe, v, profile, "bw1100", taxonomy);
const recipe = {
  hf_id: "test/hcu-model",
  meta: { title: "HCU model", slug: "hcu-model", provider: "test", tasks: ["text"],
    description: "Synthetic HCU deployment", date_updated: "2026-12-10",
    default_hardware: "bw1100", hardware: { bw1100: "verified" } },
  model: { model_id: "test/hcu-model", architecture: "moe", parameter_count: "1B",
    min_vllm_version: "0.36.0", nightly_required: true },
  features: {
    spec_decoding: { description: "MTP", args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'] },
  },
  variants: {
    default: {
      model_id: "test/hcu-int8", hub: "modelscope", precision: "int8", vram_minimum_gb: 47,
      supported_hardware: ["bw1100"], supported_frontends: ["python"], tp: 1,
      ...variant({
        install: { pip: false, docker: { vllm_version: "0.33.0", note: "HCU/DTK test image" } },
        docker_run: { detach: true },
        extra_args: ["--max-model-len", "auto", "--max-num-batched-tokens", "8192", "--max-num-seqs", "128",
          "--kv-cache-dtype", "fp8_e4m3", "--gpu-memory-utilization", "0.85", "--port", "8000"],
        extra_env: { HIP_VISIBLE_DEVICES: "0", PYTORCH_ALLOC_CONF: "pinned_max_round_threshold_mb:1024" },
      }),
    },
  },
  compatible_strategies: ["single_node_tp"],
  guide: "## Overview\n\nSynthetic HCU recipe used by platform tests.\n",
};

test("BW1100 is an explicitly declared single-HCU profile with no generic wheel", () => {
  assert.equal(profile.brand, "Hygon");
  assert.equal(profile.compute_arch, "gfx938");
  assert.equal(profile.gpu_count, 1);
  assert.equal(profile.vram_gb, 96);
  assert.equal(profile.scalable, false);
  assert.equal(profile.restricted, true);
  assert.equal(profile.requires_variant_opt_in, true);
  assert.equal(profile.requires_kv_offload_opt_in, true);
  assert.equal(isPipInstallAvailable({ model: {} }, {}, profile, "bw1100"), false);
  assert.equal(listCompatibleHardware({ model: {}, variants: { default: {} } }, taxonomy).some(([id]) => id === "bw1100"), false);
  for (const [key, option] of Object.entries(taxonomy.kv_offload)) {
    assert.equal(isKvOffloadBrandSupported(option, profile, "bw1100"), false, key);
    const result = resolveSelection(recipe, new URLSearchParams({ kv_offload: key }), strategies, taxonomy);
    assert.equal(result.rendering.argv.includes("--kv-transfer-config"), false, key);
  }
});

test("HCU requires an explicit hardware image and never inherits CUDA/ROCm pins", () => {
  for (const docker_image of [undefined, "vllm/vllm-openai:latest", { nvidia: "cuda:tag", amd: "rocm:tag", hygon: "unqualified:tag" }]) {
    const meta = metaFor({}, { model: { docker_image } });
    assert.equal(meta.brandKey, "hygon");
    assert.equal(meta.isHcu, true);
    assert.equal(meta.dockerEnabled, false);
    assert.equal(meta.image, null);
  }
  const meta = metaFor({ docker_image: "global-variant:tag" });
  assert.equal(meta.dockerEnabled, false);
});

test("HCU image pins retain exact/family/profile/preset precedence", () => {
  const p = { ...profile, docker_image: "profile:tag" };
  const v = { hardware_overrides: { hcu: { docker_image: "family:tag", docker_entrypoint: "family-bin" }, bw1100: { docker_image: image, docker_entrypoint: "vllm", install: { docker: { vllm_version: "0.33.0" } } } } };
  const resolve = (value, preset) => computeDockerMeta({ model: {} }, value, p, "bw1100", taxonomy, preset);
  assert.equal(resolve({}).image, "profile:tag");
  assert.equal(resolve(v).image, image);
  assert.equal(resolve(v).entrypoint, "vllm");
  assert.equal(resolve(v).vllmVersion, "0.33.0");
  assert.equal(resolve(v, "preset:tag").image, "preset:tag");
  assert.equal(resolve(v, "preset:tag").vllmVersion, undefined);
  delete v.hardware_overrides.bw1100;
  assert.equal(resolve(v).image, "family:tag");
  assert.equal(resolve(v).entrypoint, "family-bin");
  v.hardware_overrides.hcu.install = { docker: false };
  assert.equal(resolve(v).dockerEnabled, false);
});

test("HCU Docker shell and argv carry the tested devices, mounts, limits and entrypoint", () => {
  const meta = metaFor();
  const env = { HIP_VISIBLE_DEVICES: "0", PYTORCH_ALLOC_CONF: "pinned_max_round_threshold_mb:1024" };
  const argv = buildDockerArgv({ argv: ["vllm", "serve", "org/checkpoint"], env, meta });
  const shell = buildDockerRun({ command: "vllm serve org/checkpoint", env, ...meta });
  for (const flag of ["--device=/dev/kfd", "--device=/dev/dri", "--cap-add=SYS_PTRACE", "--privileged", "--init"]) {
    assert.ok(argv.includes(flag), flag);
    assert.ok(shell.includes(flag), flag);
  }
  for (const [flag, value] of [["--network", "host"], ["--ipc", "host"], ["--group-add", "video"], ["--security-opt", "seccomp=unconfined"], ["--entrypoint", "vllm"]]) {
    assert.deepEqual(argv.slice(argv.indexOf(flag), argv.indexOf(flag) + 2), [flag, value]);
    assert.ok(shell.includes(`${flag} ${value}`));
  }
  for (const limit of ["stack=-1:-1", "memlock=-1:-1"]) {
    assert.equal(argv[argv.indexOf(limit) - 1], "--ulimit");
    assert.ok(shell.includes(`--ulimit ${limit}`));
  }
  for (const mount of ["/opt/hyhal:/opt/hyhal:ro", "/usr/local/hyhal:/usr/local/hyhal:ro"]) {
    assert.equal(argv[argv.indexOf(mount) - 1], "-v");
    assert.ok(shell.includes(`-v ${mount}`));
  }
  assert.deepEqual(argv.slice(-3), [image, "serve", "org/checkpoint"]);
  assert.match(shell, /--entrypoint vllm registry\.example\/hcu@sha256:test \\\n  serve org\/checkpoint$/);
  assert.equal(argv.includes("--gpus"), false);
  assert.equal(argv.includes("-p"), false);
  assert.doesNotMatch(shell, /--gpus| -p |\/pod/);
});

test("entrypoint is a validated executable, with no accidental override on other GPUs", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  for (const entrypoint of ["vllm", "/usr/local/bin/vllm"]) {
    assert.ok(validate({ default: { precision: "int8", vram_minimum_gb: 47, ...variant({ docker_entrypoint: entrypoint }) } }));
  }
  for (const entrypoint of ["", "vllm serve", "vllm\nserve", 42]) {
    assert.equal(validate({ default: { precision: "int8", vram_minimum_gb: 47, ...variant({ docker_entrypoint: entrypoint }) } }), false);
  }
  const meta = computeDockerMeta({ model: {} }, variant(), taxonomy.hardware_profiles.h200, "h200");
  assert.equal(meta.entrypoint, null);
  assert.equal(meta.image, "vllm/vllm-openai:latest");
});

test("an HCU-only variant matches the schema and stays restricted to BW1100", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  const { hf_id, ...source } = recipe;
  assert.ok(validate(source), JSON.stringify(validate.errors));
  assert.equal(recipe.variants.default.model_id, "test/hcu-int8");
  assert.equal(recipe.variants.default.vram_minimum_gb, 47);
  assert.equal(isVariantHardwareSupported(recipe.variants.default, "bw1100", profile), true);
  assert.equal(isVariantHardwareSupported(recipe.variants.default, "h200", taxonomy.hardware_profiles.h200), false);
});

test("BW1100 rejects BF16 without an explicit variant opt-in", () => {
  const bf16 = { precision: "bf16", vram_minimum_gb: 88 };
  assert.equal(isVariantHardwareSupported(bf16, "bw1100", profile), false);
  assert.equal(isVariantHardwareSupported(bf16, "h200", taxonomy.hardware_profiles.h200), true);
  const mixed = { ...recipe, variants: { ...recipe.variants, bf16 } };
  const result = resolveSelection(mixed, new URLSearchParams({ hardware: "bw1100", variant: "bf16" }), strategies, taxonomy);
  assert.notDeepEqual([result.selection.hardware, result.selection.variant], ["bw1100", "bf16"]);
});

test("HCU rendering keeps the checkpoint, image version, speculation and allocator settings", () => {
  const result = resolveSelection(recipe, new URLSearchParams(), strategies, taxonomy);
  assert.equal(result.selection.hardware, "bw1100");
  const r = result.rendering;
  assert.equal(r.argv[2], recipe.variants.default.model_id);
  const value = (flag) => r.argv[r.argv.indexOf(flag) + 1];
  assert.equal(value("--tensor-parallel-size"), "1");
  assert.equal(value("--max-model-len"), "auto");
  assert.equal(value("--max-num-batched-tokens"), "8192");
  assert.equal(value("--kv-cache-dtype"), "fp8_e4m3");
  assert.equal(value("--gpu-memory-utilization"), "0.85");
  assert.equal(r.argv.includes("--served-model-name"), false);
  assert.equal(r.argv.includes("--tokenizer"), false);
  assert.equal(r.env.VLLM_USE_MODELSCOPE, "True");
  assert.equal(value("--port"), "8000");
  assert.deepEqual(JSON.parse(value("--speculative-config")), { method: "mtp", num_speculative_tokens: 2 });
  assert.equal(r.env.PYTORCH_ALLOC_CONF, "pinned_max_round_threshold_mb:1024");
  assert.equal(r.env.HIP_VISIBLE_DEVICES, "0");
  assert.equal(r.docker_vllm_version, "0.33.0");
  assert.deepEqual(r.docker_argv.slice(r.docker_argv.indexOf("--entrypoint"), r.docker_argv.indexOf("--entrypoint") + 4), ["--entrypoint", "vllm", r.docker_image, "serve"]);
  assert.deepEqual(r.docker_argv.slice(0, 3), ["docker", "run", "-d"]);
  assert.equal(r.docker_argv.includes("--name"), false);
  assert.equal(r.docker_argv[r.docker_argv.indexOf(r.docker_image) + 2], "test/hcu-int8");
  assert.ok(r.docker_argv.includes("~/.cache/modelscope:/root/.cache/modelscope"));
  assert.equal(r.docker_argv.filter((arg) => arg === "-v").length, 3);
  assert.doesNotMatch(r.docker_command, /huggingface|\/pod|\/model_fast/);
  for (const flag of ["--language-model-only", "--engram-config"]) assert.equal(r.argv.includes(flag), false, flag);
  const md = selectionMarkdown(recipe, result, { strategies, taxonomy, urls: {
    page: "https://recipes.vllm.ai/test/hcu-model",
    md: "https://recipes.vllm.ai/test/hcu-model.md",
    json: "https://recipes.vllm.ai/test/hcu-model.json",
  } });
  assert.match(md, /HCU\/DTK|HCU\/DTK 2610/);
  assert.match(md, /--entrypoint vllm/);
});

test("turning MTP off removes speculation without changing the checkpoint or image", () => {
  const features = defaultFeaturesFor(recipe, "bw1100").filter((f) => f !== "spec_decoding");
  const r = renderCommand(recipe, "default", "single_node_tp", "bw1100", 1, features, strategies, taxonomy);
  assert.equal(r.argv.includes("--speculative-config"), false);
  assert.equal(r.argv[2], recipe.variants.default.model_id);
  assert.equal(r.docker_image, image);
});

test("Docker deployment settings reject invalid detach values and unknown fields", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  for (const docker_run of [{ mounts: ["/host:/model:rw"] }, { mounts: ["relative:/model:ro"] },
    { model_path: "org/model" }, { name: "has whitespace" }, { detach: "true" }, { cache_mount: true }]) {
    assert.equal(validate({ default: { precision: "int8", vram_minimum_gb: 47, ...variant({ docker_run }) } }), false);
  }
});

const shell = [process.env.RECIPES_TEST_SHELL,
  process.platform === "win32" && path.join(process.env.ProgramFiles || "C:/Program Files", "Git/bin/bash.exe"),
  "/bin/sh"].find((file) => file && fs.existsSync(file));

test("the generated HCU shell command passes the same argv, including JSON and env values", { skip: !shell && "POSIX shell unavailable" }, () => {
  const r = resolveSelection(recipe, new URLSearchParams(), strategies, taxonomy).rendering;
  const meta = { ...metaFor(recipe.variants.default, recipe), cacheMount: "/cache:/root/.cache/huggingface" };
  const command = buildDockerRun({ command: r.command, env: r.env, ...meta });
  const script = 'docker() { printf "%s\\0" "$@"; }\n' + command;
  const result = spawnSync(shell, ["-c", script], { encoding: "utf8" });
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  const expected = buildDockerArgv({ argv: r.argv, env: r.env, meta });
  assert.deepEqual(["docker", ...result.stdout.split("\0").slice(0, -1)], expected);
});

test("install JSON pulls the resolved HCU image rather than a generic CUDA image", () => {
  const meta = metaFor();
  const install = synthesizeInstall({ model: { install: { pip: false } } }, {}, meta);
  assert.equal(install.pip, undefined);
  assert.equal(install.docker.command, `docker pull ${image}`);
});

test("HCU runtime changes do not alter the NVIDIA/AMD Docker paths", () => {
  for (const [id, expectedImage] of [["h200", "vllm/vllm-openai:latest"], ["mi355x", "vllm/vllm-openai-rocm:latest"]]) {
    const meta = computeDockerMeta({ model: {} }, {}, taxonomy.hardware_profiles[id], id);
    const argv = buildDockerArgv({ argv: ["vllm", "serve", "org/model"], env: {}, meta });
    assert.equal(meta.image, expectedImage);
    assert.equal(argv.includes("--entrypoint"), false);
    assert.equal(argv.includes("/opt/hyhal:/opt/hyhal:ro"), false);
    assert.equal(argv.includes("--gpus"), id === "h200");
    assert.equal(argv.includes("--device=/dev/kfd"), id === "mi355x");
  }
});

test("BW1100 8x is a restricted 8x 144 GB HCU node profile that serves shared multi-vendor FP8 variants at TP8", () => {
  const nodeProfile = taxonomy.hardware_profiles.bw1100_8x;
  assert.ok(nodeProfile);
  assert.equal(nodeProfile.brand, "Hygon");
  assert.equal(nodeProfile.generation, "hcu");
  assert.equal(nodeProfile.compute_arch, "gfx938");
  assert.equal(nodeProfile.gpu_count, 8);
  assert.equal(nodeProfile.vram_gb, 1152);
  assert.equal(nodeProfile.multi_node, false);
  assert.equal(nodeProfile.scalable, false);
  assert.equal(nodeProfile.restricted, true);
  assert.equal(nodeProfile.requires_variant_opt_in, undefined);
  assert.equal(nodeProfile.requires_kv_offload_opt_in, true);
  assert.equal(isPipInstallAvailable({ model: {} }, {}, nodeProfile, "bw1100_8x"), false);

  const dtkImage = "harbor.sourcefind.cn:5443/dcu/admin/base/vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10";
  const multiVendorRecipe = {
    hf_id: "zai-org/GLM-5.3",
    meta: {
      title: "GLM-5.3",
      slug: "glm-5.3",
      provider: "GLM (Z-AI)",
      tasks: ["text"],
      description: "Frontier MoE",
      date_updated: "2026-12-14",
      default_hardware: "h200",
      hardware: { h200: "verified", bw1100_8x: "verified" },
    },
    model: { model_id: "zai-org/GLM-5.3", architecture: "moe", parameter_count: "743B", min_vllm_version: "0.29.0", base_args: [] },
    variants: {
      default: {
        precision: "fp8",
        vram_minimum_gb: 893,
        hardware_overrides: {
          bw1100_8x: {
            docker_image: dtkImage,
            docker_serve_command: "vllm serve",
            install: { pip: false, docker: { vllm_version: "0.18.1" } },
            extra_env: { VLLM_HCU_USE_FLASHMLA: "1" },
          },
        },
      },
      bf16: { precision: "bf16", vram_minimum_gb: 1786 },
    },
    compatible_strategies: ["single_node_tp"],
    guide: "## Prerequisites\n\nNone.\n\n## References\n\n- https://example.com\n",
  };

  for (const [key, option] of Object.entries(taxonomy.kv_offload)) {
    assert.equal(isKvOffloadBrandSupported(option, nodeProfile, "bw1100_8x"), false, key);
    const kvRes = resolveSelection(multiVendorRecipe, new URLSearchParams({ hardware: "bw1100_8x", kv_offload: key }), strategies, taxonomy);
    assert.equal(kvRes.rendering.argv.includes("--kv-transfer-config"), false, key);
  }

  const sel = resolveSelection(multiVendorRecipe, new URLSearchParams({ hardware: "bw1100_8x" }), strategies, taxonomy);
  assert.equal(sel.selection.hardware, "bw1100_8x");
  assert.equal(sel.selection.variant, "default");
  assert.equal(sel.rendering.docker_image, dtkImage);
  assert.equal(sel.rendering.docker_vllm_version, "0.18.1");
  assert.equal(sel.rendering.argv[sel.rendering.argv.indexOf("--tensor-parallel-size") + 1], "8");
  assert.ok(sel.rendering.docker_argv.includes("/opt/hyhal:/opt/hyhal:ro"));
  assert.equal(sel.rendering.docker_argv.includes("--gpus"), false);
});
