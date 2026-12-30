// Hardware profile rules, shown on Rubin (`vr200`): its image and Docker-only
// install, precision compatibility, and which override blocks apply.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import Ajv from "ajv";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import {
  buildDockerArgv,
  buildDockerRun,
  computeDockerMeta,
  dockerMetaForDevices,
  hardwareInstall,
  hwPipOverride,
  isFeatureSupportedOnHardware,
  isModeSupported,
  isPipInstallAvailable,
  acceleratorUnit,
  isPrecisionCompatible,
  multiNodeFloor,
  hardwareOverrideEntries,
  pickDefaultHardware,
  resolveCommand,
  resolveOmniCommand,
  variantRunsOnHardware,
} from "../src/lib/command-synthesis.js";
import { resolveSelection } from "../src/lib/recipe-render.js";

const taxonomy = yaml.load(fs.readFileSync("taxonomy.yaml", "utf8"));
const profiles = taxonomy.hardware_profiles;
const vr200 = profiles.vr200;
const strategies = Object.fromEntries(
  fs.readdirSync("strategies").map((f) => [path.basename(f, ".yaml"), yaml.load(fs.readFileSync(`strategies/${f}`, "utf8"))]),
);
const IMAGE = "vllm/vllm-openai:cu134-nightly";

test("MI308X is opt-in and resolves to a single GPU for a small BF16 model", () => {
  const hw = profiles.mi308x;
  assert.equal(hw.brand, "AMD");
  assert.equal(hw.compute_arch, "gfx942");
  assert.equal(hw.gpu_count, 8);
  assert.equal(hw.vram_gb, 1536);
  const recipe = {
    meta: { hardware: {} },
    model: { model_id: "org/model", base_args: [] },
    variants: { default: { precision: "bf16", vram_minimum_gb: 67 } },
  };
  const query = new URLSearchParams({ hardware: "mi308x" });
  const select = () => resolveSelection(recipe, query, strategies, taxonomy);
  assert.ok(!select().options.hardware.includes("mi308x"));
  recipe.meta.hardware.mi308x = "verified";
  assert.equal(select().selection.hardware, "mi308x");
  const out = resolveCommand(recipe, "default", "single_node_tp", "mi308x", [], strategies, taxonomy, [], 1);
  assert.match(out.command, /--tensor-parallel-size 1\b/);
  assert.match(computeDockerMeta(recipe, {}, hw, "mi308x").image, /vllm-openai-rocm/);
});

test("D-series and MTT S5000 nodes require explicit recipe support", () => {
  for (const [id, vram] of [["intel_d_series_8x", 1280], ["mtt_s5000_8x", 640]]) {
    const hw = profiles[id];
    assert.equal(hw.gpu_count, 8);
    assert.equal(hw.vram_gb, vram);
    const r = {
      meta: { tasks: ["omni"], hardware: {} },
      model: { model_id: "org/video", base_args: [] },
      omni: { tasks: ["t2v"] },
      variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
    };
    const query = new URLSearchParams({ hardware: id });
    const select = () => resolveSelection(r, query, strategies, taxonomy);
    assert.ok(!select().options.hardware.includes(id));
    r.meta.hardware[id] = "supported";
    assert.equal(select().selection.hardware, id);
  }
});

test("single RTX 4090 is opt-in and selects an offloaded variant that fits", () => {
  const hw = profiles.rtx_4090;
  assert.equal(hw.gpu_count, 1);
  assert.equal(hw.vram_gb, 24);
  assert.equal(hw.compute_arch, "sm89");
  assert.equal(hw.restricted, true);
  assert.equal(hw.scalable, false);

  const r = {
    meta: { tasks: ["omni"], hardware: {} },
    model: { model_id: "org/image", base_args: [] },
    omni: { tasks: ["t2i"] },
    variants: {
      default: { precision: "bf16", vram_minimum_gb: 153 },
      dlo: { precision: "bf16", vram_minimum_gb: 16 },
    },
  };
  const query = new URLSearchParams("hardware=rtx_4090");
  const undeclared = resolveSelection(r, query, strategies, taxonomy);
  assert.notEqual(undeclared.selection.hardware, "rtx_4090");
  assert.ok(!undeclared.options.hardware.includes("rtx_4090"));

  r.meta.hardware.rtx_4090 = "supported";
  const selected = resolveSelection(r, query, strategies, taxonomy);
  assert.equal(selected.selection.hardware, "rtx_4090");
  assert.equal(selected.selection.variant, "dlo");
  assert.ok(selected.options.hardware.includes("rtx_4090"));
  assert.equal(variantRunsOnHardware(hw, r.variants.default, "rtx_4090"), false);
  assert.equal(variantRunsOnHardware(hw, r.variants.dlo, "rtx_4090"), true);
});

const recipe = (extra = {}) => ({
  meta: { hardware: { vr200: "supported" } },
  model: { model_id: "org/model", base_args: [], base_env: {} },
  variants: { default: { precision: "fp8", vram_minimum_gb: 100 } },
  compatible_strategies: ["single_node_tp"],
  ...extra,
});
const args = (r, hw = "vr200") => {
  const out = resolveCommand(r, "default", "single_node_tp", hw, [], strategies, taxonomy, [], 1);
  return out.command || out.head?.command || JSON.stringify(out);
};

test("the profile's image replaces the default and a recipe's general pin", () => {
  assert.equal(computeDockerMeta(recipe(), {}, vr200, "vr200").image, IMAGE);
  const pinned = recipe({ model: { docker_image: "vllm/vllm-openai:v0.18.0" } });
  assert.equal(computeDockerMeta(pinned, {}, vr200, "vr200").image, IMAGE);
  const map = recipe({ model: { docker_image: { cu129: "a:cu129", cu130: "a:cu130" } } });
  const meta = computeDockerMeta(map, {}, vr200, "vr200");
  assert.equal(meta.image, IMAGE);
  assert.equal(meta.cudaMap, null);
});

test("an exact-GPU override (how a preset pins its image) still wins", () => {
  const variant = { hardware_overrides: { vr200: { docker_image: "vllm/vllm-openai:nightly-abc" } } };
  assert.equal(computeDockerMeta(recipe(), variant, vr200, "vr200").image, "vllm/vllm-openai:nightly-abc");
});

test("other hardware keeps the recipe's pin", () => {
  const pinned = recipe({ model: { docker_image: "vllm/vllm-openai:v0.18.0" } });
  assert.equal(computeDockerMeta(pinned, {}, profiles.gb300, "gb300").image, "vllm/vllm-openai:v0.18.0");
});

test("Rubin has no pip path, whatever the recipe says; other hardware does", () => {
  const r = recipe({ model: { install: { pip: { command: "uv pip install vllm" } } } });
  assert.equal(hardwareInstall(r, {}, vr200, "vr200").pip, false);
  assert.ok(hardwareInstall(r, {}, vr200, "vr200").docker.note);
  assert.equal(hardwareInstall(r, {}, profiles.gb300, "gb300"), null);
});

test("NVFP4 runs on Blackwell and Rubin, not Hopper", () => {
  const nvfp4 = { precision: "nvfp4" };
  assert.equal(isPrecisionCompatible(vr200, nvfp4), true);
  assert.equal(isPrecisionCompatible(profiles.b200, nvfp4), true);
  assert.equal(isPrecisionCompatible(profiles.h200, nvfp4), false);
});

test("a variant's single-generation precision_hardware still narrows", () => {
  const onlyHopper = { precision: "nvfp4", precision_hardware: { generation: "hopper" } };
  assert.equal(isPrecisionCompatible(vr200, onlyHopper), false);
  assert.equal(isPrecisionCompatible(profiles.h200, onlyHopper), true);
});

test("Rubin is never the landing hardware by accident", () => {
  assert.equal(pickDefaultHardware(profiles, { precision: "nvfp4" }, recipe()), "b200");
  assert.equal(pickDefaultHardware(profiles, { precision: "fp8" }, recipe()), "h200");
  const authored = recipe({ meta: { default_hardware: "vr200", hardware: { vr200: "verified" } } });
  assert.equal(pickDefaultHardware(profiles, { precision: "fp8" }, authored), "vr200");
  const undeclared = recipe({ meta: { default_hardware: "vr200" } });
  assert.equal(pickDefaultHardware(profiles, { precision: "fp8" }, undeclared), "h200");
});

test("`rubin` and `nvidia` overrides apply on Rubin, `blackwell` doesn't", () => {
  const blocks = {
    blackwell: { extra_args: ["--bw"] },
    nvidia: { extra_args: ["--nv"] },
  };
  const fallback = args(recipe({ hardware_overrides: blocks }));
  assert.match(fallback, /--nv/);
  assert.doesNotMatch(fallback, /--bw/);
  const own = args(recipe({ hardware_overrides: { ...blocks, rubin: { extra_args: ["--rb"] } } }));
  assert.match(own, /--rb/);
  assert.doesNotMatch(own, /--nv|--bw/);
  assert.match(args(recipe({ hardware_overrides: blocks }), "gb300"), /--bw/);
});

test("the schema accepts vr200 and rubin keys", () => {
  const { properties } = buildRecipeSchema({ taxonomy, strategies });
  const validate = (key, value) => new Ajv({ strict: false }).compile(properties[key])(value);
  assert.equal(validate("hardware_overrides", { rubin: { extra_args: ["--x"] } }), true);
  assert.equal(validate("hardware_overrides", { rubinn: { extra_args: ["--x"] } }), false);
  assert.equal(validate("meta", { title: "t", slug: "s", provider: "p", description: "d", date_added: "2026-11-03", date_updated: "2026-11-03", tasks: ["text"], hardware: { vr200: "supported" } }), true);
});

test("a hardware's own pip command outranks the recipe-wide and platform defaults", () => {
  const ironwood = profiles.ironwood;
  const own = { pip: { command: "pip install plugin", note: "n" }, docker: false };
  const variant = { hardware_overrides: { ironwood: { install: own } } };
  const docker_only = recipe({ model: { install: { pip: false } } });

  // TPU has no pip tab, and a Docker-only recipe none anywhere; the command brings it back.
  assert.equal(isPipInstallAvailable(recipe(), {}, ironwood, "ironwood"), false);
  assert.equal(isPipInstallAvailable(docker_only, {}, profiles.gb300, "gb300"), false);
  assert.equal(isPipInstallAvailable(docker_only, variant, ironwood, "ironwood"), true);
  assert.deepEqual(hwPipOverride(hardwareInstall(docker_only, variant, ironwood, "ironwood")), own.pip);
  // Only on that hardware, and `pip: false` is not a command.
  assert.equal(isPipInstallAvailable(docker_only, variant, profiles.gb300, "gb300"), false);
  assert.equal(hwPipOverride({ pip: false }), null);
  // docker: false renders the bare command.
  assert.equal(computeDockerMeta(recipe(), variant, ironwood, "ironwood").dockerEnabled, false);
});

test("the schema takes a per-hardware pip command, and it must name the command", () => {
  const { properties } = buildRecipeSchema({ taxonomy, strategies });
  const validate = new Ajv({ strict: false }).compile(properties.variants);
  const variants = (install) => ({ default: { precision: "fp8", vram_minimum_gb: 1, hardware_overrides: { ironwood: { install } } } });
  assert.equal(validate(variants({ pip: { command: "x", note: "y" }, docker: false })), true);
  assert.equal(validate(variants({ pip: false })), true);
  assert.equal(validate(variants({ pip: { note: "y" } })), false);
  assert.equal(validate(variants({ pip: { command: "x", nope: "y" } })), false);
});

test("the schema accepts a per-hardware Docker shm size and rejects shell text", () => {
  const { properties } = buildRecipeSchema({ taxonomy, strategies });
  const validate = new Ajv({ strict: false }).compile(properties.variants);
  const variants = (docker_shm_size) => ({
    default: { precision: "fp8", vram_minimum_gb: 1, hardware_overrides: { ascend_910b: { docker_shm_size } } },
  });
  assert.equal(validate(variants("320g")), true);
  assert.equal(validate(variants("0.5g")), true);
  assert.equal(validate(variants("320g --ipc=host")), false);
});

test("Ascend Docker commands use explicit device mappings without privileged mode", () => {
  const argv = ["vllm", "serve", "org/model"];
  for (const [id, svm] of [
    ["ascend_310p3", true], ["ascend_910b", true], ["ascend_910b4_1_4x", true], ["ascend_910c", true],
    ["ascend_950pr", false], ["ascend_950dt_8x", false],
  ]) {
    const variant = { hardware_overrides: { [id]: { docker_image: "example/ascend:test" } } };
    const meta = computeDockerMeta(recipe(), variant, profiles[id], id);
    const shell = buildDockerRun({ command: argv.join(" "), ...meta });
    const docker = buildDockerArgv({ argv, meta });
    assert.doesNotMatch(shell, /--privileged/, id);
    assert.ok(!docker.some((arg) => arg.startsWith("--privileged")), id);
    assert.match(shell, /--net=host/, id);
    assert.ok(docker.includes("--net=host"), id);
    const devices = docker.filter((_, i) => docker[i - 1] === "--device");
    assert.deepEqual([...shell.matchAll(/--device (\S+)/g)].map((m) => m[1]), devices, id);
    assert.ok(devices.includes("/dev/davinci0"), id);
    assert.equal(devices.includes("/dev/devmm_svm"), svm, id);
  }
});

test("8-device 950 profiles expose UB independently of optional topology files", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  const argv = ["vllm", "serve", "org/model"];
  for (const id of ["ascend_950dt", "ascend_950dt_8x", "ascend_950pr_8x", "ascend_950pr", "ascend_910b", "npu", "h200"]) {
    const dt = id === "ascend_950dt" || id === "ascend_950dt_8x";
    const ub = dt || id === "ascend_950pr_8x";
    const variant = { precision: "mxfp8", vram_minimum_gb: 1, hardware_overrides: { [id]: { docker_ub: true } } };
    assert.equal(validate({ default: variant }), dt, id);
    if (!profiles[id]) continue;
    for (const v of [variant, {}]) {
      const meta = computeDockerMeta(recipe(), v, profiles[id], id);
      const shell = buildDockerRun({ command: argv.join(" "), ...meta });
      const docker = buildDockerArgv({ argv, meta });
      for (const [resource, expected] of [
        ["/dev/ummu", ub], ["/dev/uburma", ub], ["/usr/bin/urma_admin:/usr/bin/urma_admin:ro", ub],
        ["/usr/local/sbin:/usr/local/sbin:ro", ub || id === "ascend_950pr"],
        ["/lib/route.conf:/lib/route.conf:ro", dt && v === variant],
        ["/etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro", dt && v === variant],
      ]) {
        assert.equal(shell.includes(resource), expected, id);
        assert.equal(docker.includes(resource), expected, id);
      }
    }
  }
});

test("single-device 950PR PD workers request unlimited memlock only when configured", () => {
  const argv = ["vllm", "serve", "org/model"];
  const id = "ascend_950pr";
  for (const enabled of [false, true]) {
    const variant = { hardware_overrides: { [id]: enabled ? { docker_memlock: "unlimited" } : {} } };
    const meta = dockerMetaForDevices(computeDockerMeta(recipe(), variant, profiles[id], id));
    assert.equal(buildDockerRun({ command: argv.join(" "), ...meta }).includes("--ulimit memlock"), enabled);
    assert.equal(buildDockerArgv({ argv, meta }).includes("memlock=-1:-1"), enabled);
  }
});

test("Ascend model paths on exact NPUs are shared by shell and argv", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  const variants = (id, entry) => ({
    default: { precision: "int4", vram_minimum_gb: 1, hardware_overrides: { [id]: entry } },
  });
  const id = "ascend_910c";
  const entry = {
    docker_devices: ["/dev/loop0", "/dev/accel/aux-1", "/dev/davinci_manager", "/dev/davinci0"],
    docker_volumes: ["/etc/hccn.conf", "/var/log/npu", "/opt/vendor/v2.1/", "/usr/local/dcmi"],
    docker_pd_volumes: ["/etc/hixlep", "/etc/hccn.conf", "/opt/vendor/v2.1", "/etc/vendor/pd.conf"],
    docker_memlock: "unlimited",
  };
  assert.ok(validate(variants(id, entry)));
  for (const key of ["h200", "npu", "huawei", "default"]) {
    for (const [name, value] of Object.entries(entry)) {
      assert.equal(validate(variants(key, { [name]: value })), false, key + "." + name);
    }
  }
  for (const bad of [
    { docker_devices: [] }, { docker_devices: ["/dev/loop0", "/dev/loop0"] },
    { docker_volumes: ["relative"] }, { docker_volumes: ["/etc/hccn.conf:/tmp:rw"] },
    { docker_pd_volumes: ["/etc/hixlep --privileged"] }, { docker_memlock: "unlimited --privileged" },
  ]) assert.equal(validate(variants(id, bad)), false);
  const argv = ["vllm", "serve", "org/model"];
  const base = computeDockerMeta(recipe(), variants(id, entry).default, profiles[id], id);
  for (const meta of [base, dockerMetaForDevices(base), dockerMetaForDevices(base, [4, 5])]) {
    const shell = buildDockerRun({ command: argv.join(" "), ...meta });
    const docker = buildDockerArgv({ argv, meta });
    for (const resource of ["/dev/loop0", "/dev/accel/aux-1", "/dev/davinci_manager", "/usr/local/dcmi:/usr/local/dcmi",
      "/etc/hccn.conf:/etc/hccn.conf:ro", "/opt/vendor/v2.1:/opt/vendor/v2.1:ro", "/var/log/npu:/usr/slog", "memlock=-1:-1"]) {
      assert.equal(shell.split(resource).length, 2);
      assert.equal(docker.filter((arg) => arg === resource).length, 1);
    }
    for (const path of ["/etc/hixlep", "/etc/vendor/pd.conf"]) {
      const mount = path + ":" + path + ":ro";
      assert.equal(shell.includes(mount), meta !== base);
      assert.equal(docker.includes(mount), meta !== base);
    }
    assert.equal(docker.filter((arg) => arg === "/dev/davinci0").length, meta.npuDeviceIds ? 0 : 1);
    assert.equal(shell.includes("--device /dev/davinci0"), !meta.npuDeviceIds);
  }
  const other = computeDockerMeta(recipe(), variants(id, entry).default, profiles.ascend_910b, "ascend_910b");
  assert.doesNotMatch(other.gpuFlags, /loop0|hccn|hixlep|memlock|vendor|aux-1/);
  assert.match(dockerMetaForDevices(other).gpuFlags, /hccn\.conf/);
  assert.deepEqual(computeDockerMeta(recipe(), variants("h200", entry).default, profiles.h200, "h200"),
    computeDockerMeta(recipe(), {}, profiles.h200, "h200"));
});

test("Ascend workers merge model and config files with recipe mounts and reject cache conflicts", () => {
  const id = "ascend_910b";
  const config = "/etc/vendor/config.json";
  const model = "/mnt/weights";
  const env = { TEST_CONFIG_PATH: config };
  const argv = ["vllm", "serve", model];
  const metaFor = (paths) => computeDockerMeta(recipe(), {
    hardware_overrides: { [id]: { docker_volumes: paths } },
  }, profiles[id], id);
  const meta = metaFor([config, model]);
  const shell = buildDockerRun({ command: argv.join(" "), env, ...meta });
  const docker = buildDockerArgv({ argv, env, meta });
  for (const path of [config, model]) {
    const mount = path + ":" + path + ":ro";
    assert.equal(shell.split(mount).length, 2);
    assert.equal(docker.filter((arg) => arg === mount).length, 1);
  }
  const conflict = metaFor(["/root/.cache/huggingface"]);
  assert.throws(() => buildDockerRun({ command: argv.join(" "), ...conflict }), /conflicting mounts.*model cache/);
  assert.throws(() => buildDockerArgv({ argv, meta: conflict }), /conflicting mounts.*model cache/);
});

test("Ascend path syntax is enforced in the schema and unvalidated previews", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  const id = "ascend_910c";
  const variant = (entry) => ({ precision: "int4", vram_minimum_gb: 1, hardware_overrides: { [id]: entry } });
  const argv = ["vllm", "serve", "org/model"];
  const baseline = dockerMetaForDevices(computeDockerMeta(recipe(), variant({}), profiles[id], id));
  for (const field of ["docker_devices", "docker_volumes", "docker_pd_volumes"]) {
    for (const path of [42, "/", "../dir", "/a/../b", "/a/./b", "/a//b", "/a:/b:rw", "/a --privileged", "/a\n", "/a$HOME", "/a;id"]) {
      const v = variant({ [field]: [path] });
      assert.equal(validate({ default: v }), false, field + " " + path);
      const meta = dockerMetaForDevices(computeDockerMeta(recipe(), v, profiles[id], id));
      assert.equal(meta.gpuFlags, baseline.gpuFlags);
      assert.deepEqual(buildDockerArgv({ argv, meta }), buildDockerArgv({ argv, meta: baseline }));
    }
  }
  const conflict = variant({ docker_volumes: ["/var/log/npu", "/usr/slog"] });
  assert.throws(() => computeDockerMeta(recipe(), conflict, profiles[id], id), /conflicting .*mounts for \/usr\/slog/i);
});

test("an Ascend variant can opt into host IPC for shared Engram tables", () => {
  const hardware_overrides = { ascend_910c: { docker_ipc: "host", docker_shm_size: "320g" } };
  const variant = { precision: "int4", vram_minimum_gb: 64, hardware_overrides };
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.variants);
  assert.ok(validate({ default: variant }));
  const argv = ["vllm", "serve", "org/model"];
  for (const hwId of ["ascend_910c", "ascend_910b"]) {
    const meta = computeDockerMeta(recipe(), variant, profiles[hwId], hwId);
    const shell = buildDockerRun({ command: argv.join(" "), ...meta });
    const docker = buildDockerArgv({ argv, meta });
    const hostIpc = hwId === "ascend_910c";
    assert.equal(shell.includes("--ipc=host"), hostIpc);
    assert.equal(docker.includes("--ipc=host"), hostIpc);
    assert.equal(shell.includes("--shm-size=16g"), !hostIpc);
    assert.equal(docker.includes("--shm-size"), !hostIpc);
  }
  for (const key of ["gb200", "npu", "huawei", "default"]) {
    const scoped = { ...variant, hardware_overrides: { [key]: { docker_ipc: "host" } } };
    assert.equal(validate({ default: scoped }), false, key);
  }
  hardware_overrides.ascend_910c.docker_ipc = "container:other";
  assert.equal(validate({ default: variant }), false);
});

test("a hardware gate reads the most specific key, in every key the schema accepts", () => {
  const off = (hardware, id) => !isFeatureSupportedOnHardware({ hardware }, profiles[id], id);
  assert.equal(off({ ironwood: "unsupported" }, "ironwood"), true);
  assert.equal(off({ tpu: "unsupported" }, "ironwood"), true);
  assert.equal(off({ google: "unsupported" }, "ironwood"), true);
  assert.equal(off({ default: "unsupported" }, "ironwood"), true);
  assert.equal(off({ [`arch:${profiles.b300.compute_arch}`]: "unsupported" }, "b300"), true);
  assert.equal(off({ tpu: "unsupported" }, "b300"), false);
  // A more specific key re-enables what a broader one turned off.
  assert.equal(off({ blackwell: "unsupported", b300: "supported" }, "b300"), false);
  assert.equal(off({ blackwell: "unsupported", b300: "supported" }, "b200"), true);
  assert.equal(isModeSupported({}, profiles.b300, "b300"), true);
});

test("a feature gated off a hardware leaves no companion", () => {
  const features = { helper: { description: "d", args: ["--h"], hardware: { gb300: "unsupported" }, companion: { label: "H", command: "helper" } } };
  const companions = (hw) => resolveCommand(recipe({ features }), "default", "single_node_tp", hw, ["helper"], strategies, taxonomy, [], 1).companions || [];
  assert.equal(companions("gb300").length, 0);
  assert.equal(companions("b300").length, 1);
});

test("multi-node selections open on the floor of the strategy they will run", () => {
  const floors = recipe({
    compatible_strategies: ["multi_node_tp", "multi_node_tep", "pd_cluster"],
    strategy_min_gpus: { multi_node_tp: 16, multi_node_tep: 8 },
  });
  const floor = (requested) => multiNodeFloor(floors, strategies, profiles.gb200, "gb200", requested);
  // GB200 is a 4-GPU tray.
  assert.equal(floor("multi_node_tep"), 2);
  assert.equal(floor("multi_node_tp"), 4);
  // PD pools size themselves.
  assert.equal(floor("pd_cluster"), 2);
  // A strategy this selection can't run falls back to the recommendation's floor.
  assert.equal(floor("single_node_tp"), floor(null));
  assert.equal(floor("nonsense"), floor(null));
});

const dpStrategies = ["multi_node_tp_dp", "multi_node_dep"];
const dpRecipe = (strategy) => ({
  model: { model_id: "org/model", architecture: "moe", base_args: [] },
  variants: { default: { precision: "bf16", vram_minimum_gb: 1 } },
  compatible_strategies: [strategy],
  strategy_overrides: { [strategy]: { extra_args: [] } },
});
const dpCommands = (r, strategy, hw = "h200", nodes = 4, features = []) => {
  const out = resolveCommand(r, "default", strategy, hw, features, strategies, taxonomy, [], nodes);
  assert.equal(out.workerArgvs.length, nodes - 1);
  return [out.headArgv, ...out.workerArgvs];
};
const dpValue = (argv, flag) => {
  const aliases = { "-dpl": "--data-parallel-size-local", "-dp": "--data-parallel-size" };
  const i = argv.findLastIndex((t) => (aliases[t.split("=")[0]] || t.split("=")[0].replaceAll("_", "-")) === flag);
  return i < 0 ? undefined : argv[i].split("=")[1] ?? argv[i + 1];
};

test("multi-node DP sizes and all follower ranks follow strategy, hardware and preset layouts", () => {
  for (const strategy of dpStrategies) for (const layer of ["strategy", "hardware", "preset"]) {
    const r = dpRecipe(strategy);
    const so = r.strategy_overrides[strategy];
    const layout = ["--tensor-parallel-size", "4", "--data-parallel-size-local", "2"];
    if (layer === "strategy") so.extra_args = layout;
    if (layer === "hardware") so.hardware_overrides = { h200: { extra_args: layout } };
    if (layer === "preset") r.presets = { local: { hardware: "h200", strategy, default: true, args: layout } };
    dpCommands(r, strategy).forEach((argv, node) => {
      assert.deepEqual(["--tensor-parallel-size", "--data-parallel-size", "--data-parallel-size-local", "--data-parallel-start-rank"].map((f) => dpValue(argv, f)),
        ["4", "8", "2", node ? String(node * 2) : undefined], `${strategy}/${layer}/node${node}`);
    });
  }
});

test("multi-node TP+DP overrides a variant's TP and local DP together", () => {
  const strategy = "multi_node_tp_dp";
  const r = dpRecipe(strategy);
  r.variants.default.extra_args = ["--tensor-parallel-size", "4", "--data-parallel-size-local", "2"];
  dpCommands(r, strategy, "h200", 4).forEach((argv, node) => {
    assert.deepEqual(["--tensor-parallel-size", "--data-parallel-size-local", "--data-parallel-size", "--data-parallel-start-rank"].map((flag) => dpValue(argv, flag)),
      ["8", "1", "4", node ? String(node) : undefined], `node${node}`);
  });
});

test("multi-node DP defaults retain the complete command order", () => {
  for (const strategy of dpStrategies) {
    const r = dpRecipe(strategy);
    r.model.base_args = ["--max-model-len", "4096"];
    r.features = { tools: { args: ["--tool-call-parser", "hermes"] } };
    const local = strategy === "multi_node_dep" ? 8 : 1;
    dpCommands(r, strategy, "h200", 4, ["tools"]).forEach((argv, node) => {
      assert.deepEqual(argv, ["vllm", "serve", "org/model", "--max-model-len", "4096",
        ...(strategy === "multi_node_dep" ? ["--enable-expert-parallel", "--data-parallel-hybrid-lb"] : ["--tensor-parallel-size", "8"]),
        "--data-parallel-size", String(4 * local), "--data-parallel-size-local", String(local),
        "--data-parallel-address", "$HEAD_IP", ...(node ? ["--data-parallel-start-rank", String(node * local)] : []),
        "--tool-call-parser", "hermes"]);
    });
  }
});

test("multi-node DEP overrides base local DP and variant global DP but respects later overrides", () => {
  const strategy = "multi_node_dep";
  const r = dpRecipe(strategy);
  r.model.base_args = ["--data-parallel-size-local", "1"];
  // Qwen3.5 Ascend variants carry DP1 for their single-node path.
  r.variants.default.extra_args = ["--data-parallel-size", "1"];
  for (const global of [16, 32]) {
    if (global === 32) r.strategy_overrides[strategy].extra_args = ["--data-parallel-size", "32", "--data-parallel-start-rank", "16"];
    dpCommands(r, strategy, "ascend_950dt", 2).forEach((argv, node) => {
      assert.deepEqual(["--data-parallel-size", "--data-parallel-size-local", "--data-parallel-start-rank"].map((f) => dpValue(argv, f)),
        [String(global), "8", global === 32 ? "16" : node ? "8" : undefined]);
    });
  }
});

test("multi-node DP does not restore flags removed by a preset", () => {
  for (const strategy of dpStrategies) for (const flag of ["--data-parallel-size-local", "--data-parallel-size", "--data-parallel-start-rank"]) {
    const r = dpRecipe(strategy);
    r.presets = { remove: { hardware: "h200", strategy, default: true, remove_args: [flag] } };
    for (const argv of dpCommands(r, strategy)) assert.equal(dpValue(argv, flag), undefined, `${strategy}/${flag}`);
  }
});

test("multi-node DP reads local aliases and never derives NaN from an invalid local value", () => {
  for (const strategy of dpStrategies) for (const local of [["-dpl", "2"], ["--data_parallel_size_local", "2"], ["--data-parallel-size-local=2"], ["--data-parallel-size-local", "invalid"]]) {
    const r = dpRecipe(strategy);
    r.strategy_overrides[strategy].extra_args = ["--tensor-parallel-size", "4", ...local];
    const expected = local.includes("invalid") ? (strategy === "multi_node_dep" ? 8 : 1) : 2;
    dpCommands(r, strategy).forEach((argv, node) => {
      assert.equal(dpValue(argv, "--data-parallel-size"), String(4 * expected));
      assert.equal(dpValue(argv, "--data-parallel-start-rank"), node ? String(node * expected) : undefined);
      assert.equal(dpValue(argv, "--data-parallel-size-local"), local.includes("invalid") ? "invalid" : "2");
    });
  }
});

// ── hardware_overrides: one keyspace at every level ──

const hoRecipe = (extra = {}) => ({
  meta: { tasks: ["text"] },
  model: { model_id: "org/m", base_args: [] },
  variants: { default: { precision: "bf16", vram_minimum_gb: 10 } },
  compatible_strategies: ["single_node_tp"],
  ...extra,
});
const hoOut = (r, hw) => resolveCommand(r, "default", "single_node_tp", hw, [], strategies, taxonomy, [], 1);

test("hardware_overrides family keys: arch > generation > brand > default; exact separate", () => {
  const map = { default: 1, nvidia: 2, hopper: 3, "arch:sm90": 4, h200: 5 };
  assert.deepEqual(hardwareOverrideEntries(map, profiles.h200, "h200"), { general: 4, exact: 5 });
  assert.equal(hardwareOverrideEntries({ default: 1, nvidia: 2, hopper: 3 }, profiles.h200, "h200").general, 3);
  assert.equal(hardwareOverrideEntries({ default: 1, nvidia: 2 }, profiles.h200, "h200").general, 2);
  assert.equal(hardwareOverrideEntries({ default: 1, amd: 2 }, profiles.h200, "h200").general, 1);
  assert.equal(hardwareOverrideEntries({ intel: 1 }, profiles.h200, "h200").general, undefined);
});

test("exact Huawei removals preserve the selected family's flags, environment and install settings", () => {
  const r = hoRecipe();
  const variant = r.variants.default;
  const npu = {
    extra_args: ["--max-model-len", "8192"], extra_env: { KEEP: "1", DROP: "1" },
    docker_image: "test/npu:v1", install: { pip: false },
  };
  variant.hardware_overrides = {
    huawei: { extra_env: { FALLBACK: "brand" } }, npu,
    ascend_910b: { remove_env: ["DROP"] },
    ascend_910c: { remove_env: ["DROP"], extra_env: { ADD: "1" } },
  };
  for (const [hw, expected] of [
    ["ascend_910b", { KEEP: "1" }],
    ["ascend_910c", { KEEP: "1", ADD: "1" }],
    ["ascend_950dt", npu.extra_env],
  ]) {
    const profile = profiles[hw];
    for (const out of [hoOut(r, hw), resolveOmniCommand(r, "default", null, profile, hw)]) {
      assert.match(out.command, /--max-model-len 8192/);
      assert.deepEqual(out.env, expected);
    }
    assert.equal(computeDockerMeta(r, variant, profile, hw).image, npu.docker_image);
    assert.deepEqual(hardwareInstall(r, variant, profile, hw), npu.install);
  }
});

test("exact variant removals reach ordinary strategy settings while assignments keep their precedence", () => {
  const r = hoRecipe();
  const exact = { extra_env: { LAYOUT: "variant" } };
  r.variants.default.hardware_overrides = { ascend_910b: exact };
  const strategy = { env: { LAYOUT: "strategy" } };
  r.strategy_overrides = { single_node_tp: strategy };
  const render = () => hoOut(r, "ascend_910b").env.LAYOUT;
  assert.equal(render(), "strategy");
  strategy.remove_env = ["LAYOUT"];
  assert.equal(render(), "variant");
  delete strategy.remove_env;
  exact.remove_env = ["LAYOUT"];
  assert.equal(render(), undefined);
  strategy.hardware_overrides = { ascend_910b: { extra_env: { LAYOUT: "restored" } } };
  assert.equal(render(), "restored");
});

test("a recipe-level exact GPU key applies on that GPU only, after the family key", () => {
  const r = hoRecipe({
    hardware_overrides: {
      ada: { extra_args: ["--max-model-len", "32768"], extra_env: { FAMILY: "1" } },
      rtx_4090: { extra_args: ["--max-model-len", "8192"], extra_env: { EXACT: "1" } },
    },
  });
  const r4090 = hoOut(r, "rtx_4090");
  assert.deepEqual(r4090.argv.slice(-2), ["--max-model-len", "8192"]);
  assert.deepEqual(r4090.env, { FAMILY: "1", EXACT: "1" });
  const l40s = hoOut(r, "l40s");
  assert.deepEqual(l40s.argv.slice(-2), ["--max-model-len", "32768"]);
  assert.deepEqual(l40s.env, { FAMILY: "1" });
  assert.doesNotMatch(hoOut(r, "h200").command, /max-model-len/);
});

test("a strategy family key still replaces the recipe family key, not a recipe exact key", () => {
  const r = hoRecipe({
    hardware_overrides: { hopper: { extra_args: ["--recipe-family"] }, h200: { extra_args: ["--recipe-exact"] } },
    strategy_overrides: { single_node_tp: { hardware_overrides: { hopper: { extra_args: ["--strategy-family"] } } } },
  });
  const argv = hoOut(r, "h200").argv;
  assert.ok(argv.includes("--strategy-family"));
  assert.ok(argv.includes("--recipe-exact"));
  assert.ok(!argv.includes("--recipe-family"));
});

test("a variant's exact GPU value beats a family entry on the same flag or variable", () => {
  const r = hoRecipe({
    hardware_overrides: { blackwell: { extra_env: { SHARED: "family" } } },
    variants: {
      default: {
        precision: "bf16",
        vram_minimum_gb: 10,
        hardware_overrides: {
          blackwell: { extra_args: ["--moe-backend", "deep_gemm_mega_moe"] },
          dgx_spark_gb10: { extra_args: ["--moe-backend", "b12x", "--max-num-seqs", "8"], extra_env: { SHARED: "exact" } },
        },
      },
    },
  });
  const spark = hoOut(r, "dgx_spark_gb10");
  assert.equal(spark.argv[spark.argv.indexOf("--moe-backend") + 1], "b12x");
  assert.equal(spark.argv.filter((t) => t === "--moe-backend").length, 1);
  assert.equal(spark.env.SHARED, "exact");
  const b200 = hoOut(r, "b200");
  assert.equal(b200.argv[b200.argv.indexOf("--moe-backend") + 1], "deep_gemm_mega_moe");
  assert.equal(b200.env.SHARED, "family");
});

test("brand and default keys reach the command where no generation key matches", () => {
  const r = hoRecipe({ hardware_overrides: { default: { extra_args: ["--any"] }, amd: { extra_args: ["--amd"] } } });
  assert.ok(hoOut(r, "h200").argv.includes("--any"));
  assert.ok(hoOut(r, "mi355x").argv.includes("--amd"));
  assert.ok(!hoOut(r, "mi355x").argv.includes("--any"));
});

test("omni recipes read a recipe-level exact GPU key", () => {
  const r = {
    meta: { tasks: ["omni"] },
    model: { model_id: "org/image", base_args: [] },
    omni: { tasks: ["t2i"] },
    variants: { default: { precision: "bf16", vram_minimum_gb: 10 } },
    hardware_overrides: { mi355x: { extra_args: ["--no-enable-cuda-graph-decode"] } },
  };
  assert.match(resolveOmniCommand(r, "default", null, profiles.mi355x, "mi355x").command, /--no-enable-cuda-graph-decode/);
  assert.doesNotMatch(resolveOmniCommand(r, "default", null, profiles.mi300x, "mi300x").command, /--no-enable-cuda-graph-decode/);
});

test("the schema rejects override keys synthesis would ignore", () => {
  const { properties } = buildRecipeSchema({ taxonomy, strategies });
  const variants = new Ajv({ strict: false }).compile(properties.variants);
  const v = (hardware_overrides) => ({ default: { precision: "bf16", vram_minimum_gb: 10, hardware_overrides } });
  // vram_minimum_gb and docker_shm_size are read only from the GPU's own entry.
  assert.equal(variants(v({ h200: { vram_minimum_gb: 40, docker_shm_size: "32g" } })), true);
  assert.equal(variants(v({ hopper: { vram_minimum_gb: 40 } })), false);
  assert.equal(variants(v({ nvidia: { docker_shm_size: "32g" } })), false);
  assert.equal(variants(v({ hopper: { extra_args: ["--x"], docker_image: "img" } })), true);
  // PD role overrides are read only for the selected GPU's id.
  const strategyOverrides = new Ajv({ strict: false }).compile(properties.strategy_overrides);
  const role = (hardware_overrides) => ({ pd_cluster: { prefill: { hardware_overrides } } });
  assert.equal(strategyOverrides(role({ h200: { extra_args: ["--x"] } })), true);
  assert.equal(strategyOverrides(role({ hopper: { extra_args: ["--x"] } })), false);
  // Every level of recipe and strategy overrides takes the full keyspace.
  const recipeHo = new Ajv({ strict: false }).compile(properties.hardware_overrides);
  for (const key of ["rtx_4090", "ada", "nvidia", "arch:sm89", "default"]) {
    assert.equal(recipeHo({ [key]: { extra_args: ["--x"] } }), true, key);
  }
});

test("every hardware profile has the expected accelerator unit", () => {
  const expectedUnits = {
    ada: "GPU",
    amd: "GPU",
    ampere: "GPU",
    blackwell: "GPU",
    cpu: "CPU",
    hcu: "HCU",
    hopper: "GPU",
    metal: "GPU",
    musa: "GPU",
    npu: "NPU",
    ppu: "PPU",
    rubin: "GPU",
    tpu: "TPU",
    xpu: "GPU",
  };
  for (const [id, profile] of Object.entries(profiles)) {
    const { generation } = profile;
    assert.ok(Object.hasOwn(expectedUnits, generation), `Missing expected unit for ${id} (${generation})`);
    assert.equal(acceleratorUnit(profile), expectedUnits[generation], `${id} (${generation})`);
  }
});

test("accelerator unit defaults to GPU without a generation", () => {
  assert.equal(acceleratorUnit({}), "GPU");
});
