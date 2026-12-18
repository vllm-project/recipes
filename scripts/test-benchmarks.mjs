// Single-user reference benchmarks (`benchmarks:`): the command fingerprint,
// config ↔ query, staleness, ranking and deltas, validation, the policy, the
// authoring stub and the schema shape.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import yaml from "js-yaml";
import Ajv from "ajv";
import { buildRecipeSchema } from "../src/lib/recipe-schema.js";
import { contentDir } from "../src/lib/content-root.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import {
  benchmarkStub, benchmarksForFingerprint, commandFingerprint, configFromQuery, configQuery,
  defaultProtocolId, fnv1a64, protocolBenchCommand, resolveBenchmarks, validateBenchmarks,
} from "../src/lib/recipe-benchmarks.js";

const dir = contentDir();
const load = (f) => yaml.load(fs.readFileSync(f, "utf8"));
const taxonomy = load(path.join(dir, "taxonomy.yaml"));
const strategies = Object.fromEntries(
  ["strategies", "kv_store"].flatMap((d) => fs.readdirSync(path.join(dir, d))
    .filter((f) => f.endsWith(".yaml"))
    .map((f) => { const s = load(path.join(dir, d, f)); return [s.name, s]; })),
);

// A small self-contained recipe, so the test doesn't move with upstream content.
const base = () => ({
  hf_id: "example/Bench-8B",
  meta: { title: "Bench-8B", provider: "Example", description: "test", date_added: "2026-01-01", date_updated: "2026-01-01", tasks: ["text"] },
  model: { model_id: "example/Bench-8B", min_vllm_version: "0.20.0", architecture: "dense", parameter_count: "8B", active_parameters: "8B", context_length: 32768, base_args: ["--max-model-len", "32768"] },
  features: {
    reasoning: { description: "r", args: ["--reasoning-parser", "qwen3"] },
    spec_decoding: { description: "s", args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'] },
  },
  opt_in_features: ["spec_decoding"],
  variants: { default: { precision: "bf16", vram_minimum_gb: 20 }, fp8: { precision: "fp8", vram_minimum_gb: 10, model_id: "example/Bench-8B-FP8" } },
  compatible_strategies: ["single_node_tp", "multi_node_tp"],
  strategy_overrides: { single_node_tp: { tp: 1 } },
  guide: "## Overview\nx\n## Prerequisites\nx\n## References\nx\n",
});

const fp = (recipe, query) => commandFingerprint(resolveSelection(recipe, configQuery(query), strategies, taxonomy).rendering);
const entry = (recipe, config, over = {}) => ({
  config, command_fingerprint: fp(recipe, config), protocol: "c1_mtbench", tps_per_user: 100,
  vllm_version: "0.30.0", date: "2026-12-01", source: { href: "https://github.com/vllm-project/vllm/pull/1" }, ...over,
});

test("fnv1a64 is stable and 16 hex digits", () => {
  assert.equal(fnv1a64(""), "cbf29ce484222325");
  assert.equal(fnv1a64("a"), "af63dc4c8601ec8c");
});

test("fingerprint follows the command, not the spelling of the config", () => {
  const r = base();
  const a = fp(r, { hardware: "h200", variant: "default", features: ["reasoning"] });
  assert.match(a, /^[0-9a-f]{12}$/);
  // Same selection as a query string, and with a view-only param.
  assert.equal(fp(r, "hardware=h200&variant=default&features=reasoning"), a);
  assert.equal(fp(r, "https://recipes.vllm.ai/example/Bench-8B?hardware=h200&features=reasoning#x"), a);
  // Anything that changes what runs changes it.
  assert.notEqual(fp(r, { hardware: "h200", features: ["reasoning", "spec_decoding"] }), a);
  assert.notEqual(fp(r, { hardware: "h200", variant: "fp8", features: ["reasoning"] }), a);
  assert.notEqual(fp(r, { hardware: "b200", features: ["reasoning"] }), a);
  const edited = base();
  edited.model.base_args.push("--max-num-seqs", "64");
  assert.notEqual(fp(edited, { hardware: "h200", features: ["reasoning"] }), a);
});

test("an entry goes stale when the recipe's command changes", () => {
  const r = base();
  const cfg = { hardware: "h200", features: ["reasoning"] };
  r.benchmarks = [entry(r, cfg)];
  assert.equal(resolveBenchmarks(r, strategies, taxonomy)[0].stale, false);
  r.model.base_args.push("--enforce-eager");
  const [b] = resolveBenchmarks(r, strategies, taxonomy);
  assert.equal(b.stale, true);
  const { errors, warnings } = validateBenchmarks(r, strategies, taxonomy);
  assert.deepEqual(errors, []);
  assert.match(warnings[0], /stale/);
});

test("rank and deltas: same hardware + protocol, current entries only; history by config", () => {
  const r = base();
  const plain = { hardware: "h200", features: ["reasoning"] };
  const mtp = { hardware: "h200", features: ["reasoning", "spec_decoding"] };
  r.benchmarks = [
    entry(r, plain, { tps_per_user: 100 }),
    { ...entry(r, mtp, { tps_per_user: 150, date: "2026-11-01" }), command_fingerprint: "000000000000" }, // stale
    entry(r, mtp, { tps_per_user: 180, date: "2026-12-10" }),
    entry(r, { hardware: "b200", features: ["reasoning"] }, { tps_per_user: 300 }),
  ];
  const list = resolveBenchmarks(r, strategies, taxonomy);
  assert.equal(list[0].rank, 2);
  assert.equal(list[2].rank, 1);
  assert.equal(list[1].rank, null);
  assert.equal(list[2].vs_best_other, 80);        // 180 vs 100 on H200
  assert.equal(list[0].vs_best_other, -44.4);
  assert.equal(list[3].vs_best_other, null);      // alone on B200
  assert.deepEqual(list[2].vs_previous, { tps_per_user: 150, date: "2026-11-01", pct: 20 });
  // The builder's lookup: current entries for the rendered command.
  const hit = benchmarksForFingerprint(list, fp(r, mtp));
  assert.equal(hit.length, 1);
  assert.equal(hit[0].tps_per_user, 180);
  assert.deepEqual(benchmarksForFingerprint(list, null), []);
});

test("validation: unknown protocol, adjusted config", () => {
  const r = base();
  r.benchmarks = [
    entry(r, { hardware: "h200" }, { protocol: "nope" }),
    entry(r, { hardware: "h200", variant: "missing" }),
  ];
  const { errors } = validateBenchmarks(r, strategies, taxonomy);
  assert.ok(errors.some((e) => /benchmarks\[0\]\.protocol/.test(e)));
  assert.ok(errors.some((e) => /benchmarks\[1\]\.config\.variant/.test(e)));
});

test("policy: a change on/after required_from needs a current entry", () => {
  const tx = { ...taxonomy, benchmark_policy: { required_from: "2026-06-01", level: "error" } };
  const r = base();
  assert.equal(validateBenchmarks(r, strategies, tx).errors.length, 0, "older recipes are untouched");
  r.meta.date_updated = "2026-12-01";
  assert.match(validateBenchmarks(r, strategies, tx).errors[0], /single-user benchmark/);
  r.benchmarks = [entry(r, { hardware: "h200" })];
  assert.deepEqual(validateBenchmarks(r, strategies, tx).errors, []);
  r.benchmarks[0].command_fingerprint = "000000000000";
  assert.equal(validateBenchmarks(r, strategies, tx).errors.length, 1, "a stale entry doesn't satisfy it");
  const warnOnly = { ...tx, benchmark_policy: { required_from: "2026-06-01", level: "warn" } };
  assert.equal(validateBenchmarks(r, strategies, warnOnly).errors.length, 0);
  assert.ok(validateBenchmarks(r, strategies, warnOnly).warnings.some((w) => /single-user benchmark/.test(w)));
});

test("stub: config, fingerprint and protocol filled in, round-trips through the schema and resolver", () => {
  const r = base();
  const query = "hardware=h200&variant=default&strategy=single_node_tp&nodes=1&features=reasoning&frontend=python&kv_instance=0";
  const pid = defaultProtocolId(taxonomy);
  const stub = benchmarkStub({
    query, fingerprint: fp(r, query), protocolId: pid, protocol: taxonomy.benchmark_protocols[pid],
    modelId: r.model.model_id, today: "2026-12-18",
  });
  assert.match(stub, /vllm bench serve/);
  assert.doesNotMatch(stub, /kv_instance/);
  const parsed = yaml.load(stub).benchmarks[0];
  assert.deepEqual(parsed.config, configFromQuery(query));
  Object.assign(parsed, { tps_per_user: 123, tpot_ms: 8.1, ttft_ms: 40, vllm_version: "0.30.0", source: { href: "https://x" } });
  r.benchmarks = [parsed];
  const [b] = resolveBenchmarks(r, strategies, taxonomy);
  assert.equal(b.stale, false);
  assert.deepEqual(validateBenchmarks(r, strategies, taxonomy).errors, []);
});

test("protocol bench command carries the protocol's args", () => {
  const cmd = protocolBenchCommand(taxonomy.benchmark_protocols.c1_mtbench, { modelId: "example/Bench-8B" });
  assert.match(cmd, /--max-concurrency 1/);
  assert.match(cmd, /--dataset-path philschmid\/mt-bench/);
  assert.match(cmd, /--model example\/Bench-8B/);
});

test("schema: accepts a complete entry, rejects a missing value or misspelled key", () => {
  const validate = new Ajv({ allErrors: true, strict: false }).compile(buildRecipeSchema({ taxonomy, strategies }));
  const r = base();
  r.benchmarks = [entry(r, { hardware: "h200" })];
  delete r.hf_id;
  assert.equal(validate(r), true, JSON.stringify(validate.errors));
  assert.equal(validate({ ...r, benchmarks: [{ ...r.benchmarks[0], tps_per_user: undefined }] }), false);
  assert.equal(validate({ ...r, benchmarks: [{ ...r.benchmarks[0], tps_per_usr: 1 }] }), false);
  assert.equal(validate({ ...r, benchmarks: [{ ...r.benchmarks[0], config: { hardware: "not-a-gpu" } }] }), false);
});
