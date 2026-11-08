import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import Ajv from "ajv";
import { pdRoleNodes, pdRoleParallelism, presetVariantKey, resolveCommand } from "../src/lib/command-synthesis.js";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { renderCommand, resolveSelection } from "../src/lib/recipe-render.js";
import { selectionMarkdown } from "../src/lib/recipe-markdown.js";
import { contentDir } from "../src/lib/content-root.js";
import { applyOverlay, resolveScope, splitOverlay } from "../src/lib/overlay-merge.js";
import { BASELINE, applyPresetArgOps, effectivePreset, presetSelect, resolvePresetKey, validatePresets, withPreset } from "../src/lib/recipe-presets.js";
import { ascendPdPools, ascendPdRecipe } from "./fixtures/ascend-pd.mjs";

const read = (file) => yaml.load(fs.readFileSync(path.join(contentDir(), file), "utf8"));
const taxonomy = read("taxonomy.yaml");
// Serving strategies plus the KV-store deployments, merged as the build does.
const strategies = Object.fromEntries(["strategies", "kv_store"].flatMap((dir) => fs.readdirSync(path.join(contentDir(), dir))
  .filter((file) => file.endsWith(".yaml"))
  .map((file) => { const s = read(`${dir}/${file}`); return [s.name, s]; })));
strategies.pd_cluster = yaml.load(fs.readFileSync(new URL("../strategies/pd_cluster.yaml", import.meta.url), "utf8"));

function yamlFiles(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const full = path.join(dir, e.name);
    return e.isDirectory() ? yamlFiles(full) : /\.ya?ml$/.test(e.name) ? [full] : [];
  });
}

const render = (recipe, strategy, hw, preset, variant = "default") => {
  const r = resolveCommand(recipe, variant, strategy, hw, [], strategies, taxonomy,
    [], 1, null, {}, null, null, undefined, null, "http", null, preset);
  if (!r) return r;
  const { preset: _p, ...rest } = r;
  return JSON.parse(JSON.stringify(rest));
};

// The variant a link to this hardware opens on: `default` may not run there.
const variantOn = (recipe, hw) => presetVariantKey(recipe, null, taxonomy.hardware_profiles[hw], hw) ?? "default";

// Move every exact-GPU strategy block (and its role blocks) into a
// `default: true` preset: the shape a recipe migrates to.
function migrate(recipe) {
  const out = structuredClone(recipe);
  const moved = [];
  for (const [s, so] of Object.entries(out.strategy_overrides || {})) {
    const ids = new Set([
      ...Object.keys(so.hardware_overrides || {}),
      ...["prefill", "decode"].flatMap((r) => [
        ...Object.keys(so[r]?.hardware_overrides || {}),
        ...["nodes", "parallelism"].flatMap((k) => (so[r]?.[k] && typeof so[r][k] === "object" ? Object.keys(so[r][k]) : [])),
      ]),
    ].filter((k) => taxonomy.hardware_profiles[k]));
    for (const hw of ids) {
      // A recipe with its own default preset here can't take a second one
      // (one default per GPU + strategy + variants): the migrated block would
      // lose to the existing preset, so the shape this test checks can't exist.
      const hasDefault = Object.values(recipe.presets || {}).some((p) => p.default && p.hardware === hw
        && (!p.strategy || p.strategy === s) && (!p.variants?.length || p.variants.includes(variantOn(recipe, hw))));
      if (hasDefault) continue;
      const p = { label: `${hw} ${s}`, hardware: hw, strategy: s, default: true };
      const ho = so.hardware_overrides?.[hw];
      if (ho?.extra_args) p.args = ho.extra_args;
      if (ho?.extra_env) p.env = ho.extra_env;
      if (ho?.remove_env) p.remove_env = ho.remove_env;
      delete so.hardware_overrides?.[hw];
      for (const role of ["prefill", "decode"]) {
        const rho = so[role]?.hardware_overrides?.[hw];
        const r = {};
        if (rho?.extra_args) r.args = rho.extra_args;
        if (rho?.extra_env) r.env = rho.extra_env;
        if (rho?.remove_env) r.remove_env = rho.remove_env;
        delete so[role]?.hardware_overrides?.[hw];
        for (const k of ["nodes", "parallelism"]) {
          const map = so[role]?.[k];
          if (map && typeof map === "object" && Object.hasOwn(map, hw)) { r[k] = map[hw]; delete map[hw]; }
        }
        if (Object.keys(r).length) (p.roles ??= {})[role] = r;
      }
      (out.presets ??= {})[`${hw}_${s}`] = p;
      moved.push([s, hw]);
    }
  }
  return { recipe: out, moved };
}

test("moving exact-GPU strategy blocks into default presets renders identically", () => {
  let checked = 0;
  for (const file of yamlFiles(path.join(contentDir(), "models"))) {
    const recipe = yaml.load(fs.readFileSync(file, "utf8"));
    const { recipe: migrated, moved } = migrate(recipe);
    for (const [s, hw] of moved) {
      const variant = variantOn(recipe, hw);
      assert.deepEqual(render(migrated, s, hw, undefined, variant), render(recipe, s, hw, undefined, variant), `${file} ${s} ${hw} ${variant}`);
      if (s === "pd_cluster") {
        const mounted = withPreset(migrated, resolvePresetKey(migrated, hw, s, undefined, variant), hw, s);
        const prof = taxonomy.hardware_profiles[hw];
        for (const role of ["prefill", "decode"]) {
          assert.equal(pdRoleNodes(mounted, role, prof, hw), pdRoleNodes(recipe, role, prof, hw), `${file} ${hw} ${role} nodes`);
          assert.equal(pdRoleParallelism(mounted, strategies.pd_cluster, role, prof, hw),
            pdRoleParallelism(recipe, strategies.pd_cluster, role, prof, hw), `${file} ${hw} ${role} parallelism`);
        }
      }
      checked++;
    }
  }
  assert.ok(checked > 0, "no exact-GPU strategy blocks found to migrate");
});

const recipe = {
  hf_id: "test/presets",
  model: { model_id: "test/presets", base_args: ["--max-model-len", "65536"] },
  variants: { default: { precision: "fp8", vram_minimum_gb: 100 } },
  compatible_strategies: ["single_node_tp", "pd_cluster"],
  presets: {
    agentx: {
      label: "AgentX", hardware: "gb200", strategy: "single_node_tp", default: true,
      args: ["--max-num-batched-tokens", "1024"], env: { NCCL_NET_PLUGIN: "none" },
    },
    latency: { label: "Low latency", hardware: "gb200", args: ["--max-num-seqs", "4"] },
    pd: {
      label: "PD", hardware: "gb200", strategy: "pd_cluster",
      roles: { decode: { args: ["--max-num-batched-tokens", "512"] } },
    },
  },
};

test("a default preset applies; baseline and other presets are picked explicitly", () => {
  const def = resolveCommand(recipe, "default", "single_node_tp", "gb200", [], strategies, taxonomy);
  assert.equal(def.preset.selected, "agentx");
  assert.deepEqual(def.preset.options.map((p) => p.key), ["agentx", "latency"]);
  assert.match(def.command, /--max-num-batched-tokens 1024/);
  assert.equal(def.env.NCCL_NET_PLUGIN, "none");

  const base = render(recipe, "single_node_tp", "gb200", BASELINE);
  assert.doesNotMatch(base.command, /--max-num-batched-tokens/);
  assert.equal(base.env.NCCL_NET_PLUGIN, undefined);

  assert.match(render(recipe, "single_node_tp", "gb200", "latency").command, /--max-num-seqs 4/);
  // A preset for another strategy or GPU is ignored.
  assert.doesNotMatch(render(recipe, "single_node_tp", "gb200", "pd").command, /512/);
  assert.equal(resolveCommand(recipe, "default", "single_node_tp", "h200", [], strategies, taxonomy).preset, null);
});

test("a pd_cluster preset reaches only the role it names", () => {
  const r = render(recipe, "pd_cluster", "gb200", "pd");
  assert.match(r.decode.command, /--max-num-batched-tokens 512/);
  assert.doesNotMatch(r.prefill.command, /--max-num-batched-tokens 512/);
});

test("internal DP presets render a serving head and headless followers at their DP start ranks", () => {
  for (const [strategy, localDp] of [["multi_node_tp_dp", 1], ["multi_node_dep", 8]]) {
    const preset = {
      label: "Internal DP", hardware: "ascend_910b", strategy, variants: ["default"], data_parallel_lb: "internal",
      args: ["--api-server-count", "2", "--data-parallel-rpc-port", "13389"],
    };
    const r = {
      ...recipe, meta: { hardware: { ascend_910b: "supported" } },
      variants: { ...recipe.variants, other: { ...recipe.variants.default } },
      compatible_strategies: [strategy], presets: { mp: preset },
    };
    const renderNodes = (nodes, pick = "mp", hw = preset.hardware, variant = "default") =>
      renderCommand(r, variant, strategy, hw, nodes, [], strategies, taxonomy, null, null, pick);
    for (const nodes of [2, 4]) {
      const result = renderNodes(nodes);
      for (const argv of [result.head_argv, result.head_docker_argv, ...result.worker_argvs, ...result.worker_docker_argvs]) {
        assert.equal(flagValue(argv, "--data-parallel-size"), String(nodes * localDp));
        assert.equal(flagValue(argv, "--data-parallel-size-local"), String(localDp));
        assert.equal(flagValue(argv, "--data-parallel-rpc-port"), "13389");
        assert.ok(!argv.includes("--data-parallel-hybrid-lb"));
      }
      for (const argv of [result.head_argv, result.head_docker_argv]) {
        assert.equal(flagValue(argv, "--api-server-count"), "2");
        assert.ok(!argv.includes("--data-parallel-start-rank"));
        assert.ok(!argv.includes("--headless"));
      }
      assert.match(result.head_command, /--api-server-count 2/);
      assert.match(result.head_docker_command, /--api-server-count 2/);
      assert.equal(result.worker_argvs.length, nodes - 1);
      assert.deepEqual(result.worker_argv, result.worker_argvs[0]);
      for (const [i, argv] of result.worker_argvs.entries()) {
        for (const worker of [argv, result.worker_docker_argvs[i]]) {
          assert.equal(worker.filter((token) => token === "--headless").length, 1);
          assert.ok(!worker.includes("--api-server-count"));
          assert.equal(flagValue(worker, "--data-parallel-start-rank"), String((i + 1) * localDp));
        }
        for (const command of [result.worker_commands[i], result.worker_docker_commands[i]]) {
          assert.match(command, /--headless/);
          assert.doesNotMatch(command, /--api-server-count|--data-parallel-hybrid-lb/);
        }
      }
    }
    for (const result of [renderNodes(2, BASELINE), renderNodes(2, "mp", "h200"), renderNodes(2, "mp", preset.hardware, "other")]) {
      assert.equal(result.head_argv.includes("--data-parallel-hybrid-lb"), strategy === "multi_node_dep");
      assert.equal(result.worker_argv.includes("--data-parallel-hybrid-lb"), strategy === "multi_node_dep");
      assert.ok(!result.head_argv.includes("--api-server-count"));
      assert.ok(!result.worker_argv.includes("--headless"));
    }
    const query = new URLSearchParams({ strategy, hardware: preset.hardware, nodes: "2", preset: "mp" });
    const selected = resolveSelection(r, query, strategies, taxonomy);
    const expected = renderNodes(2);
    assert.deepEqual(selected.rendering.head_argv, expected.head_argv);
    assert.deepEqual(selected.rendering.worker_argvs, expected.worker_argvs);
    const markdown = selectionMarkdown(r, selected, { strategies, taxonomy,
      urls: { page: "https://example.org/test/presets", json: "https://example.org/test/presets.json" } });
    assert.ok(markdown.includes(expected.head_command));
    assert.ok(markdown.includes(expected.worker_command));
  }
});

test("a headless command drops an inherited API count and its value across native multi-node strategies", () => {
  const renderWith = (strategy, apiCount) => {
    const r = {
      ...recipe, model: { ...recipe.model, base_args: [...apiCount, "--seed", "23"] },
      compatible_strategies: [strategy], presets: {},
    };
    return renderCommand(r, "default", strategy, "h200", 2, [], strategies, taxonomy);
  };
  for (const strategy of ["multi_node_tp", "multi_node_tep", "multi_node_tp_pp"]) {
    const reference = renderWith(strategy, []);
    assert.ok(reference.worker_argv.includes("--headless"));
    for (const flag of ["--api-server-count", "-asc", "--api_server_count"]) {
      for (const tokens of [[flag, "17"], [flag + "=17"]]) {
        const result = renderWith(strategy, tokens);
        assert.ok(tokens.every((token) => result.head_argv.includes(token)), strategy + " " + tokens.join(" "));
        assert.deepEqual(result.worker_argvs, reference.worker_argvs);
        assert.deepEqual(result.worker_docker_argvs, reference.worker_docker_argvs);
        assert.deepEqual(result.worker_commands, reference.worker_commands);
        assert.deepEqual(result.worker_docker_commands, reference.worker_docker_commands);
      }
    }
  }
  const result = renderWith("multi_node_tp_dp", ["--api-server-count", "0"]);
  for (const argv of [result.head_argv, result.worker_argv]) {
    assert.ok(!argv.includes("--headless"));
    assert.equal(flagValue(argv, "--api-server-count"), "0");
  }
});

test("internal DP detects conflicting launch modes and preserves its follower rank through preset edits", () => {
  const strategy = "multi_node_tp_dp";
  const preset = { label: "Internal DP", hardware: "h200", strategy, data_parallel_lb: "internal" };
  const renderStrict = (delta) => renderCommand({
    ...recipe, compatible_strategies: [strategy], presets: { mp: { ...preset, ...delta } },
  }, "default", strategy, "h200", 2, [], strategies, taxonomy, null, null, "mp", undefined, true);
  for (const args of [
    ["--data-parallel-hybrid-lb"], ["-dpe"], ["-dpm"], ["-dpn", "0"],
    ["--data-parallel-start-rank=0"], ["--headless"],
  ]) {
    assert.throws(() => renderStrict({ args }), /internal/i, args.join(" "));
  }
  assert.throws(() => renderStrict({ remove_args: ["--data-parallel-start-rank"] }), /internal/i);
  const rendered = renderStrict({ remove_args: ["--headless"] });
  assert.ok(rendered.worker_argv.includes("--headless"));
  assert.equal(flagValue(rendered.worker_argv, "--data-parallel-start-rank"), "1");
});

test("only multi-node DP presets declare internal data parallel load balancing", () => {
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  const preset = { label: "Internal DP", hardware: "ascend_910b", strategy: "multi_node_tp_dp", data_parallel_lb: "internal" };
  const errors = (p) => validatePresets({ ...recipe, presets: { mp: p } }, taxonomy, Object.keys(strategies));
  for (const strategy of ["multi_node_tp_dp", "multi_node_dep"]) {
    const candidate = { ...preset, strategy };
    assert.ok(validate({ mp: candidate }));
    assert.deepEqual(errors(candidate), []);
  }
  assert.equal(validate({ mp: { ...preset, data_parallel_lb: "external" } }), false);
  assert.equal(validate({ mp: { ...preset, points: { tune: { label: "Tune", data_parallel_lb: "internal" } } } }), false);
  for (const field of ["head_args", "worker_args"]) {
    assert.equal(validate({ mp: { ...preset, [field]: ["--headless"] } }), false);
  }
  for (const strategy of [undefined, "single_node_tp", "multi_node_tp", "multi_node_tep", "multi_node_tp_pp", "pd_cluster"]) {
    const candidate = { ...preset, strategy };
    assert.ok(errors(candidate).some((error) => error.includes("mp.data_parallel_lb")), String(strategy));
  }
});

test("PD presets and points can remove and restore inherited environment variables per role", () => {
  const r = structuredClone(recipe);
  r.model.base_env = { SHARED: "base", BOTH_ROLES: "base" };
  r.strategy_overrides = {
    pd_cluster: { remove_env: ["SHARED"], hardware_overrides: { gb200: { extra_env: { FROM_HARDWARE: "hardware" } } } },
  };
  r.presets.pd = {
    ...r.presets.pd, env: { SHARED: "preset" }, remove_env: ["FROM_HARDWARE"],
    roles: { decode: { remove_env: ["SHARED"] } },
    points: {
      inherit: { label: "Inherit" },
      restore_only: { label: "Restore only", env: { FROM_HARDWARE: "point" } },
      restore: {
        label: "Restore", env: { FROM_HARDWARE: "point" }, remove_env: ["SHARED"],
        roles: { decode: { env: { SHARED: "decode point" }, remove_env: ["BOTH_ROLES"] } },
      },
    },
  };
  assert.ok(!Object.hasOwn(effectivePreset(r.presets.pd, "restore_only"), "remove_env"));
  const renderPoint = (preset, point) => resolveCommand(r, "default", "pd_cluster", "gb200", [], strategies, taxonomy,
    [], 1, null, {}, null, null, undefined, null, "http", null, preset, point);
  const baseline = renderPoint(BASELINE);
  assert.equal(baseline.prefill.env.FROM_HARDWARE, "hardware");
  assert.ok(!Object.hasOwn(baseline.prefill.env, "SHARED"));

  const inherited = renderPoint("pd", "inherit");
  assert.equal(inherited.prefill.env.SHARED, "preset");
  assert.ok(!Object.hasOwn(inherited.decode.env, "SHARED"));
  for (const worker of [inherited.prefill, inherited.decode]) {
    assert.ok(!Object.hasOwn(worker.env, "FROM_HARDWARE"));
    assert.equal(worker.env.BOTH_ROLES, "base");
  }

  const restored = renderPoint("pd", "restore");
  for (const worker of [restored.prefill, restored.decode]) assert.equal(worker.env.FROM_HARDWARE, "point");
  assert.ok(!Object.hasOwn(restored.prefill.env, "SHARED"));
  assert.equal(restored.prefill.env.BOTH_ROLES, "base");
  assert.equal(restored.decode.env.SHARED, "decode point");
  assert.ok(!Object.hasOwn(restored.decode.env, "BOTH_ROLES"));
});

test("a PD preset and its points supply an editable router port", () => {
  const r = structuredClone(recipe);
  const preset = r.presets.pd;
  const query = new URLSearchParams({ hardware: "gb200", strategy: "pd_cluster", preset: "pd" });
  const resolve = () => resolveSelection(r, query, strategies, taxonomy);
  const original = resolve().rendering;
  assert.ok(original.router);
  assert.equal(original.router.port, undefined);
  preset.router_port = 2999;
  preset.points = { inherit: { label: "Inherit", default: true }, alternate: { label: "Alternate", router_port: 3099 } };
  for (const [point, port] of [[null, 2999], ["alternate", 3099]]) {
    if (point) query.set("point", point);
    const selected = resolve();
    assert.equal(selected.rendering.router.port, port);
    assert.deepEqual(selected.rendering.prefill, original.prefill);
    assert.deepEqual(selected.rendering.decode, original.decode);
    assert.match(selected.rendering.router.command, /--port \$ROUTER_PORT/);
    const md = selectionMarkdown(r, selected, { strategies, taxonomy,
      urls: { page: "https://example.org/test/presets", json: "https://example.org/test/presets.json" } });
    assert.ok(md.includes('export ROUTER_PORT="${ROUTER_PORT:-' + port + '}"'));
  }
  query.set("pd_router", "smg");
  query.set("prefill_nodes", "1");
  query.set("decode_nodes", "1");
  const registered = resolve();
  assert.equal(registered.rendering.pd_router, "smg");
  assert.equal(registered.rendering.router.port, 3099);
  const registrationMd = selectionMarkdown(r, registered, { strategies, taxonomy,
    urls: { page: "https://example.org/test/presets", json: "https://example.org/test/presets.json" } });
  assert.match(registrationMd, /### Register workers[\s\S]+?export ROUTER_PORT="\${ROUTER_PORT:-3099}"/);
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  for (const port of [1, 65535, 0, 65536, 2.5, "2999"]) {
    preset.router_port = port;
    preset.points.alternate.router_port = port;
    assert.equal(validate(r.presets), port === 1 || port === 65535);
  }
  preset.strategy = "single_node_tp";
  const errors = validatePresets(r, taxonomy, r.compatible_strategies);
  assert.ok(errors.some((e) => e.includes("pd.router_port")));
  assert.ok(errors.some((e) => e.includes("pd.points.alternate.router_port")));
});

test("shared-node PD points inherit placement and rederive widths when it changes", () => {
  const preset = { shared_node: true, roles: { prefill: { tp: 2 }, decode: { parallelism: "dep", tp: 2 } },
    points: { inherit: { default: true }, dedicated: { shared_node: false },
      pinned: { shared_node: false, roles: { prefill: { tp: 4 } } } } };
  const effective = (point) => effectivePreset(preset, point, () => "tep");
  assert.equal(effective().shared_node, true);
  assert.equal(effective().roles.prefill.tp, 2);
  assert.equal(effective("dedicated").shared_node, false);
  assert.equal(effective("dedicated").roles.prefill.tp, undefined);
  assert.equal(effective("dedicated").roles.decode.tp, 2);
  assert.equal(effective("pinned").roles.prefill.tp, 4);
  delete preset.shared_node;
  preset.points.dedicated.shared_node = true;
  assert.equal(effective("dedicated").roles.prefill.tp, undefined);
});

test("shared_node validates preset and point hardware, scope and effective role counts", () => {
  const preset = { label: "PD", hardware: "gb200", strategy: "pd_cluster", roles: { decode: { nodes: 2 } },
    points: { shared: { label: "Shared", shared_node: true, roles: { decode: { nodes: 1 } } } } };
  const presets = { pd: preset };
  const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  assert.equal(schema(presets), true);
  preset.points.shared.shared_node = "yes";
  assert.equal(schema(presets), false);
  preset.points.shared.shared_node = true;
  preset.shared_node = 1;
  assert.equal(schema(presets), false);
  preset.shared_node = false;
  const errors = (tax = taxonomy) => validatePresets({ ...recipe, presets }, tax, recipe.compatible_strategies);
  assert.deepEqual(errors(), []);
  delete preset.points.shared.roles;
  assert.ok(errors().some((e) => e.includes("points.shared.roles.decode.nodes")));
  preset.roles.decode.nodes = 1;
  preset.shared_node = true;
  preset.points.shared = { label: "Resize", roles: { prefill: { nodes: 2 } } };
  assert.ok(errors().some((e) => e.includes("points.shared.roles.prefill.nodes")));
  preset.points.shared.shared_node = false;
  assert.deepEqual(errors(), []);
  for (const gpu_count of [1, 3]) {
    const tax = { ...taxonomy, hardware_profiles: { gb200: { gpu_count } } };
    assert.ok(errors(tax).some((e) => e.includes("presets.pd.shared_node")));
  }
  preset.strategy = "single_node_tp";
  assert.ok(errors().some((e) => e.includes("presets.pd.shared_node")));
  assert.ok(errors().some((e) => e.includes("points.shared.shared_node")));
});

test("dedicated PD points replace device lists and retain TP only for the same capacity or a DEP replica", () => {
  const preset = { roles: {
    prefill: { tp: 4, devices: [3, 0, 5, 2] },
    decode: { parallelism: "dep", tp: 2, devices: [0, 1, 2, 3] },
  }, points: {
    inherit: {},
    remap: { roles: { prefill: { devices: [7, 5, 3, 1] } } },
    smaller: { roles: { prefill: { devices: [2, 0] }, decode: { devices: [0, 2] } } },
    pinned: { roles: { prefill: { devices: [1, 0], tp: 2 } } },
    shared: { shared_node: true },
  } };
  const effective = (key) => effectivePreset(preset, key, () => "tep", 8).roles;
  assert.deepEqual(effective("inherit").prefill.devices, [3, 0, 5, 2]);
  assert.deepEqual(effective("remap").prefill, { devices: [7, 5, 3, 1], tp: 4 });
  assert.deepEqual(effective("smaller").prefill, { devices: [2, 0], parallelism: "tep" });
  assert.deepEqual(effective("smaller").decode, { devices: [0, 2], parallelism: "dep", tp: 2 });
  assert.equal(effective("pinned").prefill.tp, 2);
  assert.equal(effective("shared").prefill.devices, undefined);
  assert.equal(effective("shared").decode.devices, undefined);
  assert.deepEqual(effective("inherit").prefill.devices, [3, 0, 5, 2]);
  delete preset.roles.prefill.devices;
  assert.equal(effective("remap").prefill.tp, undefined);
  preset.points.remap.roles.prefill.devices = [0, 1, 2, 3, 4, 5, 6, 7];
  assert.equal(effective("remap").prefill.tp, 4);
});

test("role device IDs are unique, in range, and authored only in dedicated PD layouts", () => {
  const preset = { label: "PD", hardware: "gb200", strategy: "pd_cluster", roles: { decode: { devices: [3, 1] } },
    points: { shared: { label: "Shared", shared_node: true } } };
  const presets = { pd: preset };
  const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  const errors = () => validatePresets({ ...recipe, presets }, taxonomy, ["pd_cluster"]);
  assert.equal(schema(presets), true);
  assert.deepEqual(errors(), []);
  for (const devices of [[], [0, 0], [-1], [1.5], ["0"], "1,2"]) {
    preset.roles.decode.devices = devices;
    assert.equal(schema(presets), false);
  }
  preset.roles.decode.devices = [taxonomy.hardware_profiles.gb200.gpu_count];
  assert.ok(errors().some((error) => error.includes("presets.pd.roles.decode.devices")));
  preset.roles.decode.devices = [1, 3];
  preset.points.shared.roles = { decode: { devices: [1, 2] } };
  assert.ok(errors().some((error) => error.includes("points.shared.roles.decode.devices")));
  preset.shared_node = true;
  delete preset.points.shared.shared_node;
  assert.equal(errors().filter((error) => error.includes("shared_node assigns")).length, 2);
  delete preset.roles;
  preset.points.shared.shared_node = false;
  assert.deepEqual(errors(), []);
  assert.deepEqual(effectivePreset(preset, "shared").roles.decode.devices, [1, 2]);
});

test("PD instance entries accept role deltas and report invalid overrides at their own path", () => {
  const r = ascendPdRecipe();
  const p = r.presets.ascend_pd;
  const validate = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  const role = p.roles.prefill;
  role.instances = [{}, { engine_id: "P-west", env: { HCCL_BUFFSIZE: 256 } }];
  assert.ok(validate(r.presets));
  for (const invalid of [[], [{ engine_id: " " }], [{ tp: 2 }], [{ nodes: 1 }]]) {
    role.instances = invalid;
    assert.equal(validate(r.presets), false);
  }
  delete role.instances;
  p.points = { tuned: { label: "Tuned", roles: { decode: { instances: [
    {}, { args: ["--max-num-seqs", "8"], remove_args: ["--max-num-seqs"] },
  ] } } } };
  const errors = validatePresets(r, taxonomy, r.compatible_strategies, [], strategies.pd_cluster.connectors);
  assert.deepEqual(errors, ["presets.ascend_pd.points.tuned.roles.decode.instances[1]: --max-num-seqs is both added and removed"]);
});

test("invalid PD instance lists return a field error from validation and rendering", () => {
  const r = ascendPdRecipe();
  const preset = r.presets.ascend_pd;
  for (const field of ["args", "remove_args", "remove_env"]) {
    for (const value of [42, false, {}, "--host", null, [42]]) {
      preset.roles.prefill.instances = [{}, { args: [], remove_args: ["--port"], [field]: value }];
      const reason = `${field}: expected an array of strings`;
      const errors = validatePresets(r, taxonomy, r.compatible_strategies, [], strategies.pd_cluster.connectors);
      assert.ok(errors.includes(`presets.ascend_pd.roles.prefill.instances[1]: ${reason}`));
      assert.throws(() => renderCommand(r, "default", "pd_cluster", preset.hardware, 1, [], strategies, taxonomy,
        ascendPdPools(), null, "ascend_pd", undefined, true), (error) => error.message.includes(`prefill.instances[1]: ${reason}`));
    }
  }
});

test("shared PD points drop inherited instance lists and reject explicit instances", () => {
  const r = ascendPdRecipe();
  const preset = r.presets.ascend_pd;
  preset.roles = {
    prefill: { nodes: 1, devices: [3, 1], instances: [{}, {}] },
    decode: { nodes: 1, instances: [{}] },
  };
  preset.points = { shared: { label: "Shared", shared_node: true } };
  const errors = () => validatePresets(r, taxonomy, r.compatible_strategies, [], strategies.pd_cluster.connectors);
  assert.deepEqual(errors(), []);
  assert.deepEqual(effectivePreset(preset, "shared").roles, { prefill: { nodes: 1 }, decode: { nodes: 1 } });
  assert.equal(preset.roles.prefill.instances.length, 2);

  preset.points.shared.roles = { decode: { instances: [{}] } };
  assert.deepEqual(errors(), ["presets.ascend_pd.points.shared.roles.decode.instances: independent instances require dedicated nodes"]);
  assert.deepEqual(effectivePreset(preset, "shared").roles.decode.instances, [{}]);
});

test("preset validation", () => {
  const errs = (presets) => validatePresets({ ...recipe, presets }, taxonomy, ["single_node_tp", "pd_cluster"]);
  assert.deepEqual(errs(recipe.presets), []);
  assert.ok(errs({ a: { label: "a", hardware: "h999" } }).some((e) => /unknown hardware/.test(e)));
  assert.ok(errs({ a: { label: "a", hardware: "gb200", strategy: "multi_node_dep" } }).some((e) => /not offered/.test(e)));
  assert.ok(errs({ a: { label: "a", hardware: "gb200", roles: { decode: {} } } }).some((e) => /roles/.test(e)));
  assert.ok(errs({
    a: { label: "a", hardware: "gb200", default: true },
    b: { label: "b", hardware: "gb200", default: true },
  }).some((e) => /already the default/.test(e)));
  assert.ok(errs({ [BASELINE]: { label: "x", hardware: "gb200" } }).some((e) => /reserved/.test(e)));
});

// A lane-shaped preset: points, arg removal, JSON edits, variant scope,
// builder choices and an image pin.
const lane = {
  hf_id: "test/lane",
  model: { model_id: "test/lane", base_args: ["--block-size", "256", "--max-model-len", "65536"] },
  variants: { default: { precision: "fp8", vram_minimum_gb: 100 }, nvfp4: { precision: "nvfp4", vram_minimum_gb: 60 } },
  compatible_strategies: ["single_node_tp", "pd_cluster"],
  features: {
    spec_decoding: { modes: { mtp: { args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2,"draft_x":true}'] } } },
    tool_calling: { args: ["--enable-auto-tool-choice"] },
  },
  presets: {
    agg: {
      label: "Agg", hardware: "b200", strategy: "single_node_tp", variants: ["nvfp4"], default: true,
      image: { vllm: "vllm/vllm-openai:nightly-abc@sha256:00", dynamo: "ffff" },
      select: { frontend: "python", features: { spec_decoding: "mtp", tool_calling: false } },
      args: ["--enable-prefix-caching"],
      remove_args: ["--block-size"],
      json_args: { "--speculative-config": { num_speculative_tokens: 4, draft_x: null }, "--compilation-config": { cudagraph_capture_sizes: [1, 2] } },
      points: {
        c1: { label: "C1", concurrency: 1, args: ["--max-num-seqs", "2"] },
        c8: { label: "C8", concurrency: 8, default: true, args: ["--max-num-seqs", "16"], select: { features: { tool_calling: true } } },
      },
    },
    pd: {
      label: "PD", hardware: "b200", strategy: "pd_cluster",
      roles: { decode: { nodes: 2, args: ["--max-num-seqs", "8"] } },
      points: {
        c16: { label: "C16", roles: { decode: { args: ["--max-num-seqs", "32"] } } },
        c32: { label: "C32", roles: { decode: { nodes: 4, args: ["--max-num-seqs", "64"], json_args: { "--compilation-config": { mode: 3 } } } } },
      },
    },
  },
};
const laneRender = (variant, strategy, preset, point, feats = ["spec_decoding"]) => resolveCommand(lane, variant, strategy, "b200", feats, strategies, taxonomy,
  [], 1, null, { spec_decoding: "mtp" }, null, null, undefined, null, "http", null, preset, point);
const flagValue = (argv, f) => { const i = argv.lastIndexOf(f); return i < 0 ? undefined : argv[i + 1]; };

test("points: the default point applies, a pick selects another, and both layer on the preset", () => {
  const def = laneRender("nvfp4", "single_node_tp");
  assert.equal(def.preset.selected, "agg");
  assert.equal(def.preset.point.selected, "c8");
  assert.deepEqual(def.preset.point.options.map((pt) => pt.key), ["c1", "c8"]);
  assert.equal(flagValue(def.argv, "--max-num-seqs"), "16");
  assert.ok(def.argv.includes("--enable-prefix-caching"));
  assert.equal(flagValue(laneRender("nvfp4", "single_node_tp", undefined, "c1").argv, "--max-num-seqs"), "2");
  // An unknown point falls back to the default one.
  assert.equal(laneRender("nvfp4", "single_node_tp", undefined, "nope").preset.point.selected, "c8");
});

test("remove_args drops inherited flags; json_args edits keys inside JSON flags, features included", () => {
  const { argv } = laneRender("nvfp4", "single_node_tp");
  assert.equal(argv.includes("--block-size"), false);
  assert.equal(flagValue(argv, "--max-model-len"), "65536");
  assert.deepEqual(JSON.parse(flagValue(argv, "--speculative-config")), { method: "mtp", num_speculative_tokens: 4 });
  assert.deepEqual(JSON.parse(flagValue(argv, "--compilation-config")), { cudagraph_capture_sizes: [1, 2] });
  // Baseline keeps the inherited flag and the feature's own JSON.
  const base = laneRender("nvfp4", "single_node_tp", BASELINE);
  assert.equal(flagValue(base.argv, "--block-size"), "256");
  assert.equal(JSON.parse(flagValue(base.argv, "--speculative-config")).num_speculative_tokens, 2);
  // A toggle-owned flag is only edited: spec decoding off leaves no partial
  // --speculative-config, while a flag nothing toggles is still added.
  const off = laneRender("nvfp4", "single_node_tp", undefined, undefined, []);
  assert.equal(off.argv.includes("--speculative-config"), false);
  assert.deepEqual(JSON.parse(flagValue(off.argv, "--compilation-config")), { cudagraph_capture_sizes: [1, 2] });
  // A json_args edit on a flag whose value isn't JSON is an error, not a skip.
  assert.throws(() => applyPresetArgOps(["--block-size", "128"], { json_args: { "--block-size": { x: 1 } } }), /not a JSON object/);
  assert.throws(() => applyPresetArgOps(["--kv-cache-dtype", "fp8"], { json_args: { "--kv-cache-dtype": { x: 1 } } }), /not a JSON object/);
  // Unit level: `_` and `-` match alike, and only the last occurrence is edited.
  assert.deepEqual(
    applyPresetArgOps(["--block_size", "1", "--x-cfg", '{"a":1}', "--x_cfg", '{"a":2}'], { remove_args: ["--block-size"], json_args: { "--x-cfg": { b: 3 } } }),
    ["--x-cfg", '{"a":1}', "--x_cfg", '{"a":2,"b":3}'],
  );
});

test("variants scope a preset; select and image travel with the point", () => {
  assert.equal(laneRender("default", "single_node_tp").preset, null);
  const r = laneRender("nvfp4", "single_node_tp");
  assert.deepEqual(r.preset.select, { frontend: "python", features: { spec_decoding: "mtp", tool_calling: true } });
  assert.deepEqual(laneRender("nvfp4", "single_node_tp", undefined, "c1").preset.select.features, { spec_decoding: "mtp", tool_calling: false });
  assert.deepEqual(presetSelect(lane, "agg", "c1").features.tool_calling, false);
  assert.equal(r.preset.image.vllm, "vllm/vllm-openai:nightly-abc@sha256:00");
  const mounted = withPreset(lane, "agg", "b200", "single_node_tp", { variantKey: "nvfp4" });
  assert.equal(mounted.variants.nvfp4.hardware_overrides.b200.docker_image, "vllm/vllm-openai:nightly-abc@sha256:00");
  assert.equal(mounted.variants.default.hardware_overrides, undefined);
});

test("pd_cluster points change role args, topology and role JSON edits", () => {
  const eff = effectivePreset(lane.presets.pd, "c32");
  assert.equal(eff.roles.decode.nodes, 4);
  assert.deepEqual(eff.roles.decode.args, ["--max-num-seqs", "8", "--max-num-seqs", "64"]);
  const m = withPreset(lane, "pd", "b200", "pd_cluster", { point: "c32" });
  assert.equal(pdRoleNodes(m, "decode", taxonomy.hardware_profiles.b200, "b200"), 4);
  assert.equal(pdRoleNodes(withPreset(lane, "pd", "b200", "pd_cluster", { point: "c16" }), "decode", taxonomy.hardware_profiles.b200, "b200"), 2);
  const r = resolveCommand(lane, "default", "pd_cluster", "b200", [], strategies, taxonomy,
    [], 1, { prefill: { nodes: 1, rank: 0, parallelism: "tp" }, decode: { nodes: 4, rank: 0, parallelism: "tp" } }, {}, null, null, undefined, null, "http", null, "pd", "c32");
  assert.equal(flagValue(r.decode.argv, "--max-num-seqs"), "64");
  assert.equal(JSON.parse(flagValue(r.decode.argv, "--compilation-config")).mode, 3);
  assert.equal(r.prefill.argv.includes("--max-num-seqs"), false);

  // Ascend topology uses the existing hardware-scoped preset mechanism,
  // including point overrides, without extending the overlay merge rules.
  const fixture = ascendPdRecipe();
  fixture.presets.ascend_pd.points = { small: { label: "Small", roles: { prefill: { pp: 8 }, decode: { tp: 8 } } } };
  const mounted = withPreset(fixture, "ascend_pd", "ascend_950dt", "pd_cluster", { point: "small" });
  assert.equal(mounted.strategy_overrides.pd_cluster.prefill.pp.ascend_950dt, 8);
  assert.equal(mounted.strategy_overrides.pd_cluster.decode.tp.ascend_950dt, 8);
  const rendered = resolveCommand(fixture, "default", "pd_cluster", "ascend_950dt", [], strategies, taxonomy,
    [], 1, ascendPdPools(), {}, null, null, "python", "ascend", "http", null, "ascend_pd", "small");
  assert.equal(flagValue(rendered.prefill.argv, "--tensor-parallel-size"), "4");
  assert.equal(rendered.decode.tp, 8);
  assert.equal(rendered.decode.dpLocal, 1);
  const ctx = resolveScope({ brands: ["Huawei"] }, taxonomy);
  const core = { ...fixture, presets: {} };
  const merged = applyOverlay(core, { presets: fixture.presets }, { ctx, source: "vllm-ascend" });
  assert.deepEqual(merged.errors, []);
  assert.deepEqual(splitOverlay(merged.recipe, { ctx, source: "vllm-ascend" }).overlay.presets, fixture.presets);
  const validate = new Ajv({ allErrors: true, strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  const { hf_id: _hfId, ...authored } = fixture;
  assert.ok(validate(authored), JSON.stringify(validate.errors));
  fixture.presets.ascend_pd.roles.prefill.pp = 0;
  assert.equal(validate(authored), false);
});

test("a variant-less preset renders under the variant that runs on its hardware", () => {
  const b200 = taxonomy.hardware_profiles.b200;
  const preset = { hardware: "b200" };
  // A named variant is the author's pick and is never second-guessed.
  assert.equal(presetVariantKey(lane, { ...preset, variants: ["nvfp4"] }, b200, "b200"), "nvfp4");
  // Otherwise: `default` when it runs there …
  assert.equal(presetVariantKey(lane, preset, b200, "b200"), "default");
  // … and the one that does when it doesn't, exactly as opening the hardware
  // without `?variant=` resolves it: `default` excluded by its allowlist on
  // B200, so the NVFP4 checkpoint is what the preset publishes.
  const excluded = structuredClone(lane);
  excluded.variants.default.supported_hardware = ["h200"];
  assert.equal(presetVariantKey(excluded, preset, b200, "b200"), "nvfp4");
  // No variants at all: say so rather than inventing "default" for a
  // checkpoint the recipe doesn't contain. (The schema rejects this shape;
  // the build must not silently drop the preset if one ever leaks in.)
  const empty = structuredClone(lane);
  delete empty.variants;
  assert.equal(presetVariantKey(empty, preset, b200, "b200"), null);
});

test("a point's image fields layer over the preset's", () => {
  const p = { image: { vllm: "img:1", dynamo: "d1" }, points: { a: { label: "a", image: { dynamo: "d2" } }, b: { label: "b", image: "img:2" } } };
  assert.deepEqual(effectivePreset(p, "a").image, { vllm: "img:1", dynamo: "d2" });
  assert.deepEqual(effectivePreset(p, "b").image, { vllm: "img:2", dynamo: "d1" });
});

test("Docker-disabled recipes reject vLLM image pins on presets and points", () => {
  const recipe = structuredClone(lane);
  recipe.model.install = { docker: false };
  recipe.presets.agg.points.c1.image = "example/vllm:2";
  recipe.presets.agg.points.c8.image = { model_revision: "abc" };
  assert.deepEqual(validatePresets(recipe, taxonomy, recipe.compatible_strategies), [
    "presets.agg.image: cannot pin a vLLM image when model.install.docker is false",
    "presets.agg.points.c1.image: cannot pin a vLLM image when model.install.docker is false",
  ]);
});

test("select.kv_offload accepts only known options", () => {
  const kvIds = Object.values(strategies).filter((st) => st.deploy_type === "kv_store_lb").map((st) => st.name);
  assert.ok(kvIds.length > 0);
  const errs = (kv) => validatePresets({ ...lane, presets: { a: { label: "a", hardware: "b200", strategy: "single_node_tp", select: { kv_offload: kv } } } },
    taxonomy, ["single_node_tp", "pd_cluster"], kvIds);
  assert.deepEqual(errs(kvIds[0]), []);
  assert.deepEqual(errs(Object.keys(taxonomy.kv_offload)[0]), []);
  assert.deepEqual(errs("off"), []);
  assert.ok(errs("kv_store_typo_mooncake").some((e) => /unknown option/.test(e)));
  const validate = new Ajv({ allErrors: true, strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  const withKv = (kv) => validate({ ...structuredClone(lane), meta: { title: "t", slug: "t", provider: "p", description: "d", date_added: "2026-01-01", date_updated: "2026-01-01", tasks: ["text"] },
    presets: { a: { label: "a", hardware: "b200", select: { kv_offload: kv } } } }) || validate.errors.map((e) => e.instancePath).join(",");
  assert.match(String(withKv("kv_store_typo_mooncake")), /kv_offload/);
});

test("tp sets the single-node TP size; points can change it", () => {
  const r = {
    ...structuredClone(lane),
    presets: {
      tp: {
        label: "TP", hardware: "b200", strategy: "single_node_tp", variants: ["nvfp4"], default: true, tp: 4,
        points: { a: { label: "A" }, b: { label: "B", tp: 2 } },
      },
    },
  };
  const tpOf = (variant, point, preset) => flagValue(resolveCommand(r, variant, "single_node_tp", "b200", [], strategies, taxonomy,
    [], 1, null, {}, null, null, undefined, null, "http", null, preset, point).argv, "--tensor-parallel-size");
  assert.equal(tpOf("nvfp4", "a"), "4");
  assert.equal(tpOf("nvfp4", "b"), "2");
  // Baseline keeps the auto-fit TP (the NVFP4 fixture fits one GPU).
  assert.equal(tpOf("nvfp4", "a", BASELINE), "1");
  // Another variant keeps its own TP: the preset only mounts onto the variants it covers.
  assert.equal(tpOf("default", "a"), tpOf("default", "a", BASELINE));
});

test("a DEP preset narrowed below the node also narrows the router", () => {
  const r = {
    ...structuredClone(lane),
    compatible_strategies: ["single_node_dep"],
    presets: {
      dep: {
        label: "DEP", hardware: "b200", strategy: "single_node_dep", default: true, args: ["--data-parallel-size", "2"],
        points: { a: { label: "A" }, b: { label: "B", args: ["--data-parallel-size", "4"] } },
      },
    },
  };
  const at = (point, preset) => {
    const res = resolveCommand(r, "default", "single_node_dep", "b200", [], strategies, taxonomy,
      [], 1, null, {}, null, null, undefined, null, "http", null, preset, point);
    const router = res.companions.find((c) => c.feature === "strategy:single_node_dep").command;
    return [flagValue(res.argv, "--data-parallel-size"), router.match(/--intra-node-data-parallel-size (\d+)/)[1]];
  };
  assert.deepEqual(at("a"), ["2", "2"]);
  assert.deepEqual(at("b"), ["4", "4"]);
  assert.deepEqual(at("a", BASELINE), ["8", "8"]);
});

test("preset validation: points, select, arg ops and variants", () => {
  const errs = (presets) => validatePresets({ ...lane, presets }, taxonomy, ["single_node_tp", "pd_cluster"]);
  assert.deepEqual(errs(lane.presets), []);
  const one = (extra) => errs({ a: { label: "a", hardware: "b200", strategy: "single_node_tp", ...extra } });
  assert.ok(one({ variants: ["int4"] }).some((e) => /no variant "int4"/.test(e)));
  assert.ok(one({ select: { pd_router: "dynamo" } }).some((e) => /pd_router/.test(e)));
  assert.ok(one({ select: { frontend: "go" } }).some((e) => /unknown frontend/.test(e)));
  assert.ok(one({ select: { features: { nope: true } } }).some((e) => /no feature "nope"/.test(e)));
  assert.ok(one({ select: { features: { spec_decoding: "dflash" } } }).some((e) => /no mode "dflash"/.test(e)));
  assert.ok(one({ args: ["--x", "1"], remove_args: ["--x"] }).some((e) => /both added and removed/.test(e)));
  assert.ok(one({ json_args: { "--x": "1" } }).some((e) => /must be an object/.test(e)));
  assert.ok(one({ points: { a: { label: "a", default: true }, b: { label: "b", default: true } } }).some((e) => /more than one default point/.test(e)));
  assert.ok(one({ points: { a: { label: "a", roles: { decode: {} } } } }).some((e) => /only a pd_cluster preset has roles/.test(e)));
  assert.ok(errs({ a: { label: "a", hardware: "b200", strategy: "pd_cluster", tp: 4 } }).some((e) => /only a single_node_tp or multi_node_tp preset sets tp/.test(e)));
  assert.ok(one({ tp: 99 }).some((e) => /exceeds/.test(e)));
  assert.ok(one({ select: { nodes: 2 } }).some((e) => /only a multi_node_\* preset sets the node count/.test(e)));
  assert.ok(one({ points: { a: { label: "a", tp: 99 } } }).some((e) => /exceeds/.test(e)));
});

test("explicit parallel widths merge at points and mount only for the selected hardware", () => {
  const preset = { label: "A3", hardware: "ascend_910c", strategy: "multi_node_dep", dp: 8, tp: 1, pcp: 4,
    points: { long: { label: "Long context", dp: 2, pcp: 16 }, pipeline: { label: "Pipeline", pp: 2, pcp: 2 } } };
  const recipe = { presets: { a3: preset } };
  const errors = (p) => validatePresets({ presets: { a3: p } }, taxonomy, Object.keys(strategies));
  const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  assert.ok(schema(recipe.presets));
  assert.deepEqual(errors(preset), []);
  const key = preset.hardware;
  const high = withPreset(recipe, "a3", key, preset.strategy, { point: "pipeline" }).strategy_overrides.multi_node_dep;
  const long = withPreset(recipe, "a3", key, preset.strategy, { point: "long" }).strategy_overrides.multi_node_dep;
  assert.deepEqual(high.dp, { [key]: 8 });
  assert.deepEqual(high.pp, { [key]: 2 });
  assert.deepEqual(long.dp, { [key]: 2 });
  assert.deepEqual(long.pcp, { [key]: 16 });
  assert.equal(long.pp, undefined);
  assert.equal(withPreset(recipe, BASELINE, key, preset.strategy), recipe);
  assert.equal(schema({ bad: { ...preset, dp: 0 } }), false);
  assert.equal(schema({ bad: { ...preset, points: { p: { label: "Bad", pp: 0.5 } } } }), false);
  assert.ok(errors({ ...preset, strategy: "single_node_dpa_tp" }).some((e) => e.includes(".dp:")));
  assert.ok(errors({ ...preset, dp: undefined, pp: 2, points: {} }).some((e) => e.includes(".pp:")));
});

test("a PD role's explicit DP width follows the point's effective mode", () => {
  const preset = { label: "A3 PD", hardware: "ascend_910c", strategy: "pd_cluster",
    roles: { prefill: { parallelism: "dep", dp: 2, pp: 2, tp: 2 } },
    points: { p: { label: "One replica", roles: { prefill: { parallelism: "tp", dp: 1 } } } } };
  const recipe = { presets: { a3: preset } };
  const schema = new Ajv({ strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }).properties.presets);
  assert.ok(schema(recipe.presets));
  assert.deepEqual(validatePresets(recipe, taxonomy, ["pd_cluster"]), []);
  assert.deepEqual(withPreset(recipe, "a3", preset.hardware, preset.strategy).strategy_overrides.pd_cluster.prefill.dp,
    { ascend_910c: 1 });
  delete preset.points.p.roles.prefill.dp;
  assert.ok(validatePresets(recipe, taxonomy, ["pd_cluster"]).some((e) => e.includes("points.p.roles.prefill.dp")));
  preset.roles.prefill.dp = -1;
  assert.equal(schema(recipe.presets), false);
});

// A preset is evidence that someone ran that configuration on that GPU, so a
// variant it names has to be a variant that runs there. The pair can't be
// checked in `validatePresets` (compatibility is synthesized from precision +
// `supported_hardware` + single-node fit, not read off the YAML), so these go
// through the real build: a validator that exists only in a test copy proves
// nothing about what ships.
const recipeFixture = (preset, defaultVariant = "{ precision: bf16, vram_minimum_gb: 20 }", hardware = "h200", metaExtra = "") => `meta:
  title: "Preset Fixture"
  slug: "preset-fixture"
  provider: "Example"
  description: "Fixture for the preset variant check."
  date_added: 2026-01-01
  date_updated: 2026-01-01
  tasks: [text]
${metaExtra}model:
  model_id: "example/preset-fixture"
  min_vllm_version: "0.30.0"
  architecture: dense
  parameter_count: "8B"
  active_parameters: "8B"
  context_length: 8192
variants:
  default: ${defaultVariant}
  nvfp4: { precision: nvfp4, vram_minimum_gb: 10 }
  fp8: { precision: fp8, vram_minimum_gb: 10 }
  gb300_only: { precision: fp8, vram_minimum_gb: 10, supported_hardware: [gb300] }
compatible_strategies: [single_node_tp]
presets:
  lane:
    label: "Lane"
    hardware: ${hardware}
${preset}
guide: |
  ## Overview
  Fixture.
`;

// Build one fixture recipe in an isolated content tree (the real taxonomy and
// strategies, so the compatibility rules under test are the shipping ones).
function buildFixture(preset, defaultVariant, hardware, metaExtra) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-preset-variants-"));
  const content = path.join(dir, "content");
  fs.mkdirSync(path.join(content, "models/example"), { recursive: true });
  for (const name of ["taxonomy.yaml", "platforms.yaml", "strategies", "kv_store"]) {
    fs.cpSync(path.join(contentDir(), name), path.join(content, name), { recursive: true });
  }
  fs.writeFileSync(path.join(content, "models/example/preset-fixture.yaml"), recipeFixture(preset, defaultVariant, hardware, metaExtra));
  const run = spawnSync(process.execPath, ["scripts/build-recipes-api.mjs"], {
    cwd: path.resolve(import.meta.dirname, ".."),
    env: { ...process.env, RECIPES_CONTENT_DIR: content, RECIPES_PUBLIC_DIR: path.join(dir, "public") },
    encoding: "utf8",
  });
  fs.rmSync(dir, { recursive: true, force: true });
  assert.equal(run.error, undefined);
  return { status: run.status, stdout: run.stdout, stderr: run.stderr };
}

test("a preset naming a variant that cannot run on its hardware fails the build", () => {
  // `nvfp4` is a checkpoint format the precision gate keeps off Hopper, and
  // `gb300_only` is the author's own `supported_hardware`. Each names the rule
  // it broke, because the fix differs: one is "pick the FP8 lane", the other
  // is "widen supported_hardware".
  for (const [variant, reason] of [
    ["nvfp4", /nvfp4 is not supported on h200/],
    ["gb300_only", /supported_hardware is gb300/],
  ]) {
    const { status, stderr } = buildFixture(`    variants: [${variant}]`);
    assert.equal(status, 1, `build should fail for ${variant}`);
    assert.match(stderr, /Invalid preset variants/);
    assert.match(stderr, new RegExp(`presets\\.lane\\.variants: "${variant}" cannot run on h200`));
    assert.match(stderr, reason);
  }
});

test("a preset that leaves the variant to the fallback warns when default cannot run there", () => {
  // Legitimate shape — the lane was run on a variant it should have named — but
  // silently serving the recipe's `default` checkpoint on a GPU the recipe
  // excludes is how a published command ends up wrong. Warn, naming the likely
  // intent; do not fail, since a recipe may have no better variant and the
  // builder still reconciles by picking one that fits.
  const { status, stdout, stderr } = buildFixture("", "{ precision: nvfp4, vram_minimum_gb: 10 }");
  assert.equal(status, 0, stderr);
  assert.match(stderr, /presets\.lane: omits variants, but "default" cannot run on h200/);
  assert.match(stderr, /nvfp4 is not supported on h200/);
  assert.match(stdout, /✓ JSON API: 1 models/);
});

test("a preset whose variant does run on its hardware builds clean", () => {
  for (const preset of ["    variants: [default]", ""]) {
    const { status, stderr } = buildFixture(preset);
    assert.equal(status, 0, stderr);
    assert.doesNotMatch(stderr, /presets\.lane/);
  }
});

test("a preset with a variant already named by the recipe for its hardware does not warn", () => {
  // The recipe names the variant this GPU runs in `meta.default_variant`
  // (or `meta.supported_variants`), so the preset is published under that
  // variant, not a guess from `default`; warning would name a variant the
  // author never pointed at.
  const nvfp4Default = "{ precision: nvfp4, vram_minimum_gb: 10 }";
  for (const metaExtra of [
    "  default_variant:\n    h200: fp8\n",
    "  supported_variants:\n    h200: [fp8]\n",
  ]) {
    const { status, stderr } = buildFixture("", nvfp4Default, "h200", metaExtra);
    assert.equal(status, 0, stderr);
    assert.doesNotMatch(stderr, /presets\.lane/);
  }
  // A `default_variant` naming the variant that cannot run there still warns.
  const { status, stderr } = buildFixture("", nvfp4Default, "h200", "  default_variant:\n    h200: nvfp4\n");
  assert.equal(status, 0, stderr);
  assert.match(stderr, /presets\.lane: omits variants, but "default" cannot run on h200/);
});

test("an opt-in profile names its own fix, not a fit budget that cannot help", () => {
  // Apple profiles exclude every variant that declares no `supported_hardware`
  // (`requires_variant_opt_in`), so a BF16 default is ruled out by that rule
  // and not by its footprint — adding nodes cannot make it run. The message has
  // to say so, or the author edits the wrong thing.
  const { status, stderr } = buildFixture("    variants: [default]", undefined, "apple_32gb");
  assert.equal(status, 1);
  assert.match(stderr, /presets\.lane\.variants: "default" cannot run on apple_32gb/);
  assert.match(stderr, /apple_32gb requires an explicit supported_hardware entry/);
  assert.doesNotMatch(stderr, /do not fit single-node/);
});

test("an overlay adds only presets for its own hardware, and split moves them back", () => {
  const ctx = resolveScope({ brands: ["Huawei"] }, taxonomy);
  const opts = { ctx, source: "vllm-ascend" };
  const ascend = { presets: { a3: { label: "A3", hardware: "ascend_910c", runbook: "…" } } };
  const merged = applyOverlay(recipe, ascend, opts);
  assert.deepEqual(merged.errors, []);
  assert.equal(merged.recipe.presets.a3.hardware, "ascend_910c");
  assert.ok(applyOverlay(recipe, { presets: { x: { label: "x", hardware: "gb200" } } }, opts).errors.length);
  assert.ok(applyOverlay(recipe, { presets: { agentx: { label: "x", hardware: "ascend_910c" } } }, opts).errors.length);
  const { core, overlay } = splitOverlay(merged.recipe, opts);
  assert.deepEqual(overlay.presets, ascend.presets);
  assert.deepEqual(core.presets, recipe.presets);
  const topology = (tp, pp, dp) => ({ strategy_overrides: { pd_cluster: { decode: { tp, pp, dp } } } });
  const owner = topology({ default: 1 }, { default: 1 }, { default: 1 });
  const addition = topology({ ascend_950dt: 4 }, { ascend_950dt: 1 }, { ascend_950dt: 2 });
  const extended = applyOverlay(owner, addition, opts);
  assert.deepEqual(extended.errors, []);
  const split = splitOverlay(extended.recipe, opts);
  assert.deepEqual(split.core, owner);
  assert.deepEqual(split.overlay.strategy_overrides, addition.strategy_overrides);
  assert.deepEqual(applyOverlay(split.core, split.overlay, opts).recipe, extended.recipe);
  assert.ok(applyOverlay(owner, topology({ h200: 4 }, { h200: 1 }, { h200: 2 }), opts).errors.length);
  assert.ok(applyOverlay(topology(1, 1, 2), addition, opts).errors.length, "overlays must not promote owner scalars to maps");
});

// A UMBP lane on MI355X whose server runs with an SSD tier: the preset
// reconfigures the KV Offload option's companion instead of describing it in
// the runbook.
const umbpLane = {
  hf_id: "test/umbp",
  meta: { title: "t", slug: "t", provider: "p", description: "d", date_added: "2026-01-01", date_updated: "2026-01-01", tasks: ["text"] },
  model: { model_id: "test/umbp", base_args: ["--max-model-len", "65536"] },
  variants: { default: { precision: "fp8", vram_minimum_gb: 100 } },
  compatible_strategies: ["single_node_tp", "multi_node_tp"],
  kv_offload_support: { umbp: "verified" },
  presets: {
    ssd: {
      label: "SSD", hardware: "mi355x", strategy: "single_node_tp",
      select: { kv_offload: "umbp" },
      companion_overrides: {
        "kv_offload:umbp": {
          description: "SSD-tiered UMBP server.",
          env: { UMBP_DRAM_CAPACITY: "64000000000", SSD_BYTES: "2000000000000", TRACK_KEYS: "2000000" },
          command: "# Run in the preset's image.\nstart_umbp_ssd_server \"$SSD_BYTES\"",
        },
      },
      points: {
        lazy: { label: "lazy" },
        eager: { label: "eager", companion_overrides: { "kv_offload:umbp": { env: { SSD_BYTES: "6000000000000", TRACK_KEYS: null } } } },
      },
    },
  },
};
const umbpRender = (point, kv = "umbp", preset = "ssd") => resolveCommand(umbpLane, "default", "single_node_tp", "mi355x", [], strategies, taxonomy,
  [], 1, null, {}, kv, null, undefined, null, "http", null, preset, point);

test("companion_overrides reconfigure a running companion; points layer env and null drops a key", () => {
  const umbp = (r) => r.companions.find((c) => c.feature === "kv_offload:umbp");
  const lazy = umbp(umbpRender("lazy"));
  assert.equal(lazy.label, taxonomy.kv_offload.umbp.companion.label, "same companion, same tab");
  assert.match(lazy.description, /^SSD-tiered UMBP server\./);
  assert.equal(lazy.command, [
    "# Run in the preset's image.",
    "export UMBP_DRAM_CAPACITY=64000000000",
    "export SSD_BYTES=2000000000000",
    "export TRACK_KEYS=2000000",
    "start_umbp_ssd_server \"$SSD_BYTES\"",
  ].join("\n"), "exports follow the leading comments");
  const eager = umbp(umbpRender("eager"));
  assert.match(eager.command, /export SSD_BYTES=6000000000000/);
  assert.doesNotMatch(eager.command, /TRACK_KEYS/);
  assert.match(eager.command, /start_umbp_ssd_server/, "an env-only point keeps the preset's command");
  // Baseline renders the option's own companion.
  assert.equal(umbp(umbpRender(undefined, "umbp", BASELINE)).command, String(taxonomy.kv_offload.umbp.companion.command).trimEnd());
  // Env alone keeps the companion's command, after its own notes.
  const envOnly = { ...umbpLane, presets: { ssd: { ...umbpLane.presets.ssd, points: undefined,
    companion_overrides: { "kv_offload:umbp": { env: { UMBP_DRAM_CAPACITY: "64000000000" } } } } } };
  const c = resolveCommand(envOnly, "default", "single_node_tp", "mi355x", [], strategies, taxonomy,
    [], 1, null, {}, "umbp", null, undefined, null, "http", null, "ssd").companions[0].command.split("\n");
  const at = c.indexOf("export UMBP_DRAM_CAPACITY=64000000000");
  assert.ok(at > 0 && c.slice(0, at).every((l) => l.startsWith("#")) && !c[at + 1].startsWith("#"));
  // …and the default command reads the exported capacity instead of assigning its own.
  assert.ok(c.some((l) => l.includes("UMBP_DRAM_CAPACITY=${UMBP_DRAM_CAPACITY:-")));
});

test("an env-only override of a variable the command assigns itself is reported, not silently ignored", () => {
  const envOnly = (env, command) => ({ ...umbpLane, presets: { ssd: { label: "s", hardware: "mi355x", strategy: "single_node_tp", select: { kv_offload: "umbp" },
    companion_overrides: { "kv_offload:umbp": { env, ...(command ? { command } : {}) } } } } });
  const warnings = (r) => resolveCommand(r, "default", "single_node_tp", "mi355x", [], strategies, taxonomy,
    [], 1, null, {}, "umbp", null, undefined, null, "http", null, "ssd").presetWarnings || [];
  // The default command pins hugepages off with a command-local assignment.
  assert.deepEqual(warnings(envOnly({ UMBP_DRAM_USE_HUGEPAGES: "1" })),
    ["companion_overrides: kv_offload:umbp env UMBP_DRAM_USE_HUGEPAGES is assigned by the companion's own command, so the export can't change it; replace the command"]);
  assert.throws(() => renderCommand(envOnly({ UMBP_DRAM_USE_HUGEPAGES: "1" }), "default", "single_node_tp", "mi355x", 1, [], strategies, taxonomy, null, null, "ssd", undefined, true),
    /UMBP_DRAM_USE_HUGEPAGES is assigned by the companion's own command/);
  // Assignments that refer back to the variable keep the exported value.
  assert.deepEqual(warnings(envOnly({ UMBP_DRAM_CAPACITY: "64000000000", LD_LIBRARY_PATH: "/opt/x" })), []);
  // A replacement command is checked too, `export KEY=` included; a null env value exports nothing.
  assert.equal(warnings(envOnly({ A: "1", B: "2" }, "export A=0\nB=${B:-0} run")).length, 1);
  assert.deepEqual(warnings(envOnly({ A: null }, "export A=0\nrun")), []);
});

test("a strategy companion's override keeps its placeholders, launch order and install line", () => {
  const dpaRecipe = {
    ...structuredClone(umbpLane), kv_offload_support: undefined, compatible_strategies: ["single_node_dpa_tp"],
    presets: { r: { label: "r", hardware: "h200", strategy: "single_node_dpa_tp",
      companion_overrides: { "strategy:single_node_dpa_tp": { description: "Lane router.", env: { RUST_LOG: "info" },
        command: "vllm-router --intra-node-data-parallel-size {dp_size} --worker-urls http://localhost:{port}" } } } },
  };
  const base = resolveCommand({ ...dpaRecipe, presets: undefined }, "default", "single_node_dpa_tp", "h200", [], strategies, taxonomy).companions[0];
  const r = resolveCommand(dpaRecipe, "default", "single_node_dpa_tp", "h200", [], strategies, taxonomy,
    [], 1, null, {}, null, null, undefined, null, "http", null, "r");
  const [c] = r.companions;
  assert.equal(r.presetWarnings, undefined);
  assert.equal(c.after, true);
  const dp = base.command.match(/--intra-node-data-parallel-size (\d+)/)[1];
  const port = base.command.match(/localhost:(\d+)/)[1];
  assert.equal(c.command, `export RUST_LOG=info\nvllm-router --intra-node-data-parallel-size ${dp} --worker-urls http://localhost:${port}`);
  assert.match(c.description, /^Lane router\. Requires: /);
});

test("an override of a companion that isn't running warns in the builder and fails a strict rendering", () => {
  const off = umbpRender("lazy", null);
  assert.equal(off.companions, undefined);
  assert.deepEqual(off.presetWarnings, ["companion_overrides: kv_offload:umbp has no companion running in this configuration"]);
  assert.equal(umbpRender("lazy").presetWarnings, undefined);
  // Strict renderings apply the preset's select, so the companion runs…
  const ok = renderCommand(umbpLane, "default", "single_node_tp", "mi355x", 1, [], strategies, taxonomy, null, null, "ssd", "eager", true);
  assert.match(ok.companions[0].command, /6000000000000/);
  // …and fail when the select doesn't turn the option on.
  const noSelect = structuredClone(umbpLane);
  delete noSelect.presets.ssd.select;
  assert.throws(() => renderCommand(noSelect, "default", "single_node_tp", "mi355x", 1, [], strategies, taxonomy, null, null, "ssd", "lazy", true),
    /kv_offload:umbp has no companion running/);
});

test("companion_overrides validation: single-node strategy, known ids, schema", () => {
  const errs = (p) => validatePresets({ ...umbpLane, features: { lmc: { args: [] } }, presets: { a: { label: "a", hardware: "mi355x", ...p } } },
    taxonomy, umbpLane.compatible_strategies);
  const o = (id) => ({ companion_overrides: { [id]: { command: "x" } } });
  assert.deepEqual(errs({ strategy: "single_node_tp", ...o("kv_offload:umbp") }), []);
  assert.deepEqual(errs({ strategy: "single_node_tp", points: { p: { label: "p", ...o("kv_offload:umbp") } } }), []);
  assert.ok(errs({ strategy: "multi_node_tp", ...o("kv_offload:umbp") }).some((e) => /only a single_node_\* preset/.test(e)));
  assert.ok(errs(o("kv_offload:umbp")).some((e) => /only a single_node_\* preset/.test(e)), "a strategy-less preset reaches multi-node too");
  assert.ok(errs({ strategy: "single_node_tp", ...o("kv_offload:nope") }).some((e) => /kv_offload:nope: no such companion/.test(e)));
  assert.ok(errs({ strategy: "single_node_tp", ...o("kv_offload:simple") }).some((e) => /kv_offload:simple: no such companion/.test(e)), "an option without a companion");
  assert.ok(errs({ strategy: "single_node_tp", ...o("lmc") }).some((e) => /lmc: no such companion/.test(e)), "a feature without a companion");
  assert.ok(errs({ strategy: "single_node_tp", ...o("strategy:single_node_dep") }).some((e) => /no such companion/.test(e)));
  assert.ok(errs({ strategy: "single_node_tp", points: { p: { label: "p", ...o("kv_offload:nope") } } }).some((e) => /points\.p\.companion_overrides/.test(e)));
  const validate = new Ajv({ allErrors: true, strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  // The fixture isn't a complete recipe: only errors under /presets count.
  const ok = (override) => {
    validate({ ...structuredClone(umbpLane), presets: { a: { label: "a", hardware: "mi355x", strategy: "single_node_tp", companion_overrides: override } } });
    return !(validate.errors || []).some((e) => e.instancePath.startsWith("/presets"));
  };
  assert.ok(ok({ "kv_offload:umbp": { env: { A: "1", B: null } } }));
  assert.ok(!ok({ "kv_offload:umbp": {} }), "an empty override");
  assert.ok(!ok({ "kv_offload:umbp": { cmd: "x" } }), "a misspelled key");
  assert.ok(!ok({ "KV:umbp": { command: "x" } }), "a malformed id");
});
