// JSON Schema (draft-07) for a recipe YAML. Generated from the taxonomy and
// strategy YAMLs so hardware / strategy / frontend / task enums never drift
// from the renderer, published at /recipe.schema.json for editors, and
// enforced on every recipe by scripts/build-recipes-api.mjs.
//
// It checks structure — known keys (a misspelled key is an error, since the
// renderer silently ignores unknown ones), value types, and vocabulary ids.
// Cross-field rules (mode references, hardware semantics, frontends) stay in
// the build script's validators. SCHEMA.md documents every field.

import { CLIENT_ENDPOINT_PATTERN, CLIENT_RESERVED_BENCHMARK_ARG_PATTERN } from "./recipe-clients.js";
import { ASCEND_DOCKER_PATH, supportsAscendUb } from "./ascend-docker.js";

const strings = { type: "array", items: { type: "string" } };
const envValue = { type: ["string", "number", "boolean"] };
const envName = { type: "string", pattern: "^[A-Za-z_][A-Za-z0-9_]*$" };
const removeEnv = { type: "array", items: envName };
const envMap = {
  type: "object",
  propertyNames: envName,
  additionalProperties: envValue,
};
const date = { type: "string", pattern: "^\\d{4}-\\d{2}-\\d{2}$" };

function obj(properties, { required, extra = false, description } = {}) {
  return {
    type: "object",
    ...(description ? { description } : {}),
    properties,
    ...(required ? { required } : {}),
    additionalProperties: extra,
  };
}

// Map whose keys are drawn from `keys` (a property-name schema).
function keyed(keys, value, description) {
  return { type: "object", ...(description ? { description } : {}), propertyNames: keys, additionalProperties: value };
}

export function buildRecipeSchema({ taxonomy, strategies }) {
  const profiles = taxonomy?.hardware_profiles || {};
  const profileIds = Object.keys(profiles);
  const generations = [...new Set(Object.values(profiles).map((p) => p.generation).filter(Boolean))];
  const brands = [...new Set(Object.values(profiles).map((p) => p.brand).filter(Boolean))];
  const archs = [...new Set(Object.values(profiles).map((p) => p.compute_arch).filter(Boolean))];
  const frontends = Object.keys(taxonomy?.frontends || {});
  const tasks = (taxonomy?.tasks || []).map((t) => (typeof t === "string" ? t : t.id));
  const kvOffload = Object.keys(taxonomy?.kv_offload || {});
  const all = Object.values(strategies || {});
  const kvStores = all.filter((s) => s.deploy_type === "kv_store_lb").map((s) => s.name);
  const serving = all.filter((s) => s.deploy_type !== "kv_store_lb").map((s) => s.name);

  const gpuId = { enum: profileIds };
  // Hardware-keyed maps accept an exact profile id, a generation, a lowercase
  // brand, `default`, or an `arch:<compute_arch>` selector.
  const hwKey = {
    anyOf: [
      { enum: [...new Set([...profileIds, ...generations, ...brands.map((b) => b.toLowerCase()), "default"])] },
      { pattern: `^arch:(${archs.join("|")})$` },
    ],
  };
  const strategyId = { enum: serving };
  const when = obj({
    hardware: { type: "array", minItems: 1, items: { anyOf: [{ enum: [...new Set([...profileIds, ...generations, ...brands.map((b) => b.toLowerCase())])] }, { pattern: `^arch:(${archs.join("|")})$` }] } },
    strategies: { type: "array", minItems: 1, items: strategyId },
    variants: { type: "array", minItems: 1, items: { type: "string" } },
    features: { type: "array", minItems: 1, items: { type: "string" } },
  });
  const status = { enum: ["verified", "supported", "unsupported"] };
  const dcpSizes = { type: "array", items: { type: "integer", minimum: 2 }, uniqueItems: true };
  const intOrHwMap = { anyOf: [{ type: "integer", minimum: 1 }, keyed(hwKey, { type: "integer", minimum: 1 })] };
  const argsEnv = obj({ args: strings, env: envMap });
  const extraArgsEnv = (more = {}) => obj({ extra_args: strings, extra_env: envMap, remove_env: removeEnv, ...more });
  // Hardware-scoped removals target one of the taxonomy's Huawei profiles.
  const removeEnvOverrides = {
    properties: Object.fromEntries(profileIds.filter((id) => profiles[id].brand === "Huawei").map((id) => [id, true])),
    additionalProperties: { properties: { remove_env: false } },
  };

  const mode = obj({
    label: { type: "string" },
    description: { type: "string" },
    args: strings,
    env: envMap,
    variants: strings,
    hardware: keyed(hwKey, { enum: ["unsupported", "supported"] }),
    hardware_overrides: keyed(hwKey, argsEnv),
  });

  const feature = obj({
    description: { type: "string" },
    label: { type: "string" },
    args: strings,
    env: envMap,
    strategies: { type: "array", items: strategyId },
    hardware: keyed(hwKey, { enum: ["unsupported", "supported"] }),
    hardware_overrides: keyed(hwKey, obj({ args: strings, env: envMap, kv_connector: { type: "object" } })),
    default_mode: { type: "string" },
    modes: { type: "object", additionalProperties: mode },
    companion: obj({ label: { type: "string" }, description: { type: "string" }, command: { type: "string" } }, { required: ["label", "command"] }),
    kv_connector: { type: "object", required: ["kv_connector"], properties: { kv_connector: { type: "string" } } },
    replica_scaled: { type: "object", additionalProperties: { type: "number", exclusiveMinimum: 0 } },
    pd_roles: { type: "array", items: { enum: ["prefill", "decode"] }, minItems: 1 },
  }, { required: ["description"] });
  // Sizing and PD roles qualify the feature's own connector.
  feature.dependencies = { replica_scaled: ["kv_connector"], pd_roles: ["kv_connector"] };

  const installTab = { anyOf: [{ type: "boolean" }, { type: "null" }, obj({ command: { type: "string" }, note: { type: "string" } })] };
  const install = obj({ pip: installTab, docker: installTab });

  const dockerPaths = {
    type: "array", minItems: 1, uniqueItems: true,
    items: { type: "string", pattern: ASCEND_DOCKER_PATH.source },
  };
  const npuDocker = {
    docker_ipc: { const: "host" },
    docker_devices: dockerPaths,
    docker_volumes: dockerPaths,
    docker_pd_volumes: dockerPaths,
    docker_memlock: { const: "unlimited" },
  };
  const npuDockerOverrides = {
    properties: Object.fromEntries(profileIds.filter((id) => profiles[id].generation === "npu").map((id) => [id, true])),
    additionalProperties: { properties: Object.fromEntries(Object.keys(npuDocker).map((key) => [key, false])) },
  };
  const ubOverrides = {
    properties: Object.fromEntries(profileIds.filter(supportsAscendUb).map((id) => [id, true])),
    additionalProperties: { properties: { docker_ub: false } },
  };

  // Synthesis reads these only from the selected GPU's own entry, never from a
  // generation, brand, arch or `default` key, where they would be ignored.
  const exactOnlyOverrides = {
    properties: Object.fromEntries(profileIds.map((id) => [id, true])),
    additionalProperties: { properties: { vram_minimum_gb: false, docker_shm_size: false } },
  };

  const dockerImage = { anyOf: [{ type: "string" }, { type: "object", additionalProperties: { type: "string" }, not: { required: ["ppu"] } }] };
  const variant = obj({
    precision: { type: "string", description: "bf16 | fp16 | fp8 | int8 | awq | gptq | int4 | nvfp4 | fp4 | mxfp4 | mxfp8 | …" },
    vram_minimum_gb: { type: "number", minimum: 0 },
    description: { type: "string" },
    label: { type: "string" },
    model_id: { type: "string", pattern: "^[^/\\s]+/[^/\\s]+$" },
    hub: { enum: Object.keys(taxonomy?.model_hubs || {}) },
    base_args: strings,
    install,
    supported_features: strings,
    supported_frontends: { type: "array", items: { enum: frontends } },
    extra_args: strings,
    extra_env: envMap,
    remove_env: removeEnv,
    docker_image: { type: "string" },
    min_vllm_version: { type: "string" },
    nightly_required: { type: "boolean" },
    tp: intOrHwMap,
    supported_hardware: { type: "array", items: { anyOf: [gpuId, { pattern: `^arch:(${archs.join("|")})$` }] } },
    precision_hardware: obj({ brand: { enum: brands }, generation: { enum: generations } }),
    default_modes: { type: "object", additionalProperties: { type: "string" } },
    // Generation and exact GPU keys can both set args, env, and Docker or
    // install overrides. A Docker version belongs beside its image pin.
    hardware_overrides: {
      ...keyed(hwKey, {
        ...extraArgsEnv({
          vram_minimum_gb: { type: "number", minimum: 0 },
          docker_image: { type: "string" },
          ...npuDocker,
          docker_ub: { const: true },
          docker_shm_size: { type: "string", pattern: "^[0-9]+(?:\\.[0-9]+)?[bkmgBKMG]?$" },
          docker_serve_command: { type: "string" },
          docker_entrypoint: { type: "string", pattern: "^\\S+$", description: "Single executable passed as docker run --entrypoint; docker_serve_command supplies its CMD prefix." },
          docker_run: obj({
            detach: { type: "boolean" },
          }),
          install: obj({
            pip: { anyOf: [{ type: "boolean" }, obj({ command: { type: "string" }, note: { type: "string" } }, { required: ["command"] })] },
            docker: { anyOf: [{ type: "boolean" }, obj({ note: { type: "string" }, vllm_version: { type: "string", pattern: "^[0-9]+\\.[0-9]+\\.[0-9]+$" } })] },
          }),
        }),
        if: {
          required: ["install"],
          properties: {
            install: {
              required: ["docker"],
              properties: { docker: { type: "object", required: ["vllm_version"] } },
            },
          },
        },
        then: { required: ["docker_image"], properties: { docker_image: { minLength: 1 } } },
      }),
      allOf: [npuDockerOverrides, exactOnlyOverrides, ubOverrides, removeEnvOverrides],
    },
  }, { required: ["precision", "vram_minimum_gb"] });

  const pdMode = { enum: ["tp", "tep", "dep"] };
  const pdDpLb = { enum: ["internal", "external"] };
  const pdRole = obj({
    nodes: intOrHwMap,
    parallelism: { anyOf: [pdMode, keyed(hwKey, pdMode)] },
    // Explicit DP on vLLM or Ascend Router, or inferred DEP on Ascend Router.
    data_parallel_lb: { anyOf: [pdDpLb, keyed(hwKey, pdDpLb)] },
    dp: intOrHwMap,
    tp: intOrHwMap,
    pp: intOrHwMap,
    pcp: intOrHwMap,
    vllm_args: strings,
    env: envMap,
    remove_env: removeEnv,
    parallel_flag: { type: "string" },
    // Read only for the selected GPU's own id (presets mount here too).
    hardware_overrides: { ...keyed(gpuId, extraArgsEnv()), allOf: [removeEnvOverrides] },
  });

  const strategyOverride = obj({
    tp: intOrHwMap,
    extra_args: strings,
    extra_env: envMap,
    env: envMap,
    remove_env: removeEnv,
    vllm_args: strings,
    hardware_overrides: { ...keyed(hwKey, extraArgsEnv()), allOf: [removeEnvOverrides] },
    prefill: pdRole,
    decode: pdRole,
    router: obj({ intra_node_data_parallel_size: { type: "integer", minimum: 1 } }),
    pool_modes: { type: "array", items: { enum: ["tp", "tep", "dep"] } },
  });

  const omniTask = {
    anyOf: [
      { type: "string" },
      obj({
        id: { type: "string" },
        key: { type: "string" },
        label: { type: "string" },
        model_id: { type: "string" },
        vram_minimum_gb: { type: "number", minimum: 0 },
        description: { type: "string" },
        extra_args: strings,
        curl: { type: "string" },
        benchmark: { type: "string" },
        endpoint: { type: "string" },
        axes: { type: "object", additionalProperties: { type: "string" } },
        // Resolved by exact profile id only (resolveOmniTaskForHardware).
        hardware_overrides: keyed(gpuId, obj({ curl: { type: "string" }, extra_args: strings, vram_minimum_gb: { type: "number", minimum: 0 } })),
      }, { required: ["id"] }),
    ],
  };

  return {
    $schema: "http://json-schema.org/draft-07/schema#",
    $id: "https://recipes.vllm.ai/recipe.schema.json",
    title: "vLLM recipe",
    description: "A recipe YAML at models/<hf_org>/<hf_repo>.yaml. Field reference: https://github.com/vllm-project/recipes/blob/main/SCHEMA.md",
    type: "object",
    required: ["meta", "model", "variants", "compatible_strategies", "guide"],
    additionalProperties: false,
    // Omni already owns its task-specific request/benchmark declarations.
    if: { properties: { meta: { properties: { tasks: { contains: { const: "omni" } } } } } },
    then: { not: { required: ["client"] } },
    properties: {
      meta: obj({
        title: { type: "string" },
        slug: { type: "string" },
        provider: { type: "string" },
        description: { type: "string" },
        date_added: date,
        date_updated: date,
        difficulty: { type: "string", description: "Deprecated: nothing reads it. Omit it in new recipes." },
        tasks: { type: "array", minItems: 1, items: { enum: tasks } },
        performance_headline: { type: "string" },
        related_recipes: strings,
        default_hardware: gpuId,
        // Overlay-owned recipes only: false = no generic NVIDIA/AMD variants (derive-hardware.js).
        generic_variants: { type: "boolean" },
        default_variant: keyed(hwKey, { type: "string" }),
        supported_variants: {
          ...keyed(gpuId, {
            type: "array", minItems: 1, uniqueItems: true, items: { type: "string", minLength: 1 },
          }, "Limit each listed hardware profile to these variant keys. Omitted profiles keep their usual eligibility rules."),
          minProperties: 1,
        },
        hardware: keyed(gpuId, status, "verified = tested end-to-end; supported = declared (lists a restricted profile) without a verified claim; unsupported = confirmed blocker today"),
        platforms: { type: "array", items: { anyOf: [{ type: "string" }, obj({ id: { type: "string" }, install: { type: "string" }, url: { type: "string" }, blurb: { type: "string" }, script: { type: "string" } }, { required: ["id"] })] } },
      }, { required: ["title", "provider", "description", "date_updated", "tasks"] }),

      model: {
        ...obj({
          model_id: { type: "string", pattern: "^[^/\\s]+/[^/\\s]+$" },
          min_vllm_version: { type: "string" },
          architecture: { enum: ["dense", "moe"] },
          parameter_count: { type: "string" },
          active_parameters: { type: "string" },
          context_length: { type: "integer", minimum: 0 },      // 0 for omni (non-LLM) checkpoints
          base_args: strings,
          base_env: envMap,
          default_frontend: { enum: frontends },
          docker_image: dockerImage,
          docker_source: obj({ mount_path: { type: "string" } }),
          install,
          nightly_required: { type: "boolean" },
          flashinfer_autotune: { type: "boolean" },
          smg_grpc: obj({ reasoning_parser: { type: "string" }, tool_call_parser: { type: "string" } }),
          supports_dcp: { type: "boolean" },
        }, { required: ["model_id", "architecture", "parameter_count"] }),
        // `<frontend>_frontend: unsupported` opts a non-default frontend out.
        patternProperties: { [`^(${frontends.join("|")})_frontend$`]: { const: "unsupported" } },
      },

      client: obj({
        endpoint: { type: "string", pattern: CLIENT_ENDPOINT_PATTERN },
        request_body: {
          type: "object",
          minProperties: 1,
          propertyNames: { not: { const: "model" } },
          additionalProperties: true,
        },
        benchmark: obj({
          backend: { type: "string", minLength: 1 },
          dataset_name: { type: "string", minLength: 1 },
          args: { type: "array", items: { type: "string", not: { pattern: CLIENT_RESERVED_BENCHMARK_ARG_PATTERN } } },
        }, { required: ["backend", "dataset_name"] }),
      }, { required: ["endpoint", "request_body", "benchmark"] }),

      dependencies: {
        type: "array",
        items: obj({
          command: { type: "string" },
          note: { type: "string" },
          optional: { type: "boolean" },
          brand: { anyOf: [{ enum: brands }, { type: "array", items: { enum: brands } }] },
          install_modes: { type: "array", items: { enum: ["pip", "docker"] } },
        }, { required: ["command"] }),
      },

      features: { type: "object", additionalProperties: feature },
      opt_in_features: strings,
      hardware_opt_in_features: keyed(gpuId, strings),         // looked up by exact profile id
      variants: { type: "object", required: ["default"], additionalProperties: variant },
      compatible_strategies: { type: "array", items: strategyId },
      decode_context_parallel: obj({
        sizes: { anyOf: [dcpSizes, keyed(hwKey, dcpSizes)] },
        comm_backend: { type: "string" },
        match_tp: { type: "boolean" },
      }, { required: ["sizes"] }),
      default_strategy: strategyId,
      strategy_min_gpus: {
        anyOf: [
          { type: "integer", minimum: 1 },
          keyed({ anyOf: [strategyId, gpuId] }, { anyOf: [{ type: "integer", minimum: 1 }, keyed(strategyId, { type: "integer", minimum: 1 })] }),
        ],
      },
      kv_cache_strategy_hardware: keyed({ enum: kvStores }, keyed(gpuId, { const: "unsupported" })),
      kv_offload_support: keyed({ enum: kvOffload }, status),
      strategy_hardware: keyed(strategyId, keyed(hwKey, { enum: ["supported", "unsupported"] })),
      hardware_overrides: { ...keyed(hwKey, extraArgsEnv({ install_note: { type: "string" } })), allOf: [removeEnvOverrides] },
      // looked up by exact profile id
      hardware_notes: keyed(gpuId, obj({ title: { type: "string" }, body: { type: "string" }, link: obj({ href: { type: "string" }, label: { type: "string" } }) }, { required: ["body"] })),
      strategy_overrides: {
        ...keyed(strategyId, strategyOverride),
        properties: Object.fromEntries(["single_node_tp", "multi_node_tp"].map((id) => [
          id, obj({ ...strategyOverride.properties, pcp: intOrHwMap }),
        ])),
      },
      // Tuned presets (recipe-presets.js): a named delta for one exact GPU,
      // optionally one strategy. Keys are lowercase ids; `baseline` is reserved.
      presets: (() => {
        const jsonArgs = keyed({ pattern: "^--" }, { type: "object" }, "edits to JSON-valued flags: keys to set, null deletes");
        const delta = { args: strings, env: envMap, remove_env: removeEnv, remove_args: { type: "array", items: { type: "string", pattern: "^--" } }, json_args: jsonArgs };
        const id = { type: "string", pattern: "^[a-z][a-z0-9_]*$" };
        const ids = { type: "array", minItems: 1, uniqueItems: true, items: id };
        const port = { type: "integer", minimum: 1, maximum: 65535 };
        const poolProcess = obj({
          id, host: id,
          group: id, node_rank: { type: "integer", minimum: 0 }, headless: { type: "boolean" },
          args: strings, env: envMap,
          devices: { type: "array", minItems: 1, uniqueItems: true, items: { type: "integer", minimum: 0 } },
          dp_start: { type: "integer", minimum: 0 }, local_dp: { type: "integer", minimum: 1 },
          http_port: port, kv_port: { anyOf: [port, { type: "string", pattern: "^[0-9]{1,5}$" }] },
          http_ports: { type: "array", minItems: 1, uniqueItems: true, items: port },
          lookup_id: { anyOf: [{ type: "integer", minimum: 0 }, { type: "string", pattern: "^[A-Za-z0-9_.-]+$" }] },
        }, { required: ["id", "host", "devices", "dp_start", "local_dp"] });
        const stage = obj({
          start: ids,
          wait: { anyOf: [
            { const: "http_ready" },
            obj({ http_ready: ids }, { required: ["http_ready"] }),
            obj({ process: id, log_contains: { type: "string", minLength: 1 } }, { required: ["process", "log_contains"] }),
          ] },
        });
        // Pool step ids may contain hyphens; host ids may not.
        const stepId = { type: "string", pattern: "^[a-z][a-z0-9_-]*$" };
        const pdLaunch = obj({
          hosts: ids,
          setup_url: { type: "string", pattern: "^https://[^\\s<>]+$", description: "Pool prerequisites in the model's deployment guide" },
          memcache_storage: { enum: ["ssd", "dram"] },
          memcache_client_only: { type: "boolean", description: "Require zero capacity in embedded Memcache clients served by standalone providers" },
          model_path: { type: "string", minLength: 1, description: "Prepared model location inside the serving container" },
          unset_env: { type: "array", uniqueItems: true, items: { type: "string", pattern: "^[A-Za-z_][A-Za-z0-9_]*$" } },
          container: obj({
            host_prep: { type: "string", description: "Run on the host before docker run" },
            reuse_host_prep: { type: "string", description: "Read-only host checks when connecting to an existing Memcache pool" },
            note: { type: "string" },
            name: { type: "string", minLength: 1 },
            shm_size: { type: "string", pattern: "^[0-9]+[kKmMgG]?[bB]?$" },
            ipc: { const: "host" },
            volumes: { ...strings, description: "Extra -v mounts beyond the hardware defaults" },
            devices: { ...strings, description: "Extra --device mappings, such as a dedicated SSD" },
            passthrough_env: { type: "array", uniqueItems: true, items: { type: "string", pattern: "^[A-Za-z_][A-Za-z0-9_]*$" } },
          }, { description: "One container per host before any other step" }),
          pool_config: { type: "array", minItems: 1, items: obj({
            id: stepId, label: { type: "string" }, host: id,
            roles: { type: "array", minItems: 1, uniqueItems: true, items: { enum: ["prefill", "decode"] } },
            path: { type: "string", minLength: 1 }, default: { type: "string", minLength: 1 }, note: { type: "string" },
            content: { type: ["object", "array"] }, text: { type: "string" },
            memcache_template: { enum: ["mmc-meta.conf", "mmc-local.conf", false], description: "Image INI template to override, or false when text supplies the complete Memcache configuration" },
          }, { required: ["id", "path"] }) },
          pool_service: { type: "array", minItems: 1, items: obj({
            id: stepId, label: { type: "string" }, host: id, description: { type: "string" }, note: { type: "string" },
            command: { type: "string", minLength: 1 },
            memcache_config: stepId, memcache_storage: { enum: ["dram", "ssd"] },
            ready_when: { type: "string", minLength: 1 },
          }, { required: ["id", "host", "command"] }) },
          proxy: obj({ host: id, bind: { type: "string", minLength: 1 }, mode: { enum: ["standard", "layerwise"] }, args: strings }, { required: ["host"] }),
          stages: { type: "array", minItems: 1, items: { ...stage, minProperties: 1 } },
        }, { required: ["hosts", "proxy"] });
        const instance = obj({ ...delta, engine_id: { type: "string", pattern: "\\S" } });
        const size = { type: "integer", minimum: 1 };
        const widths = { dp: size, tp: size, pp: size, pcp: size };
        const role = obj({ ...delta, nodes: { type: "integer", minimum: 1 }, parallelism: pdMode,
          instances: { type: "array", minItems: 1, items: instance },
          processes: { type: "array", minItems: 1, items: poolProcess }, rank_arg: { enum: ["rank", "start_rank"] },
          data_parallel_lb: pdDpLb,
          devices: { type: "array", minItems: 1, uniqueItems: true, items: { type: "integer", minimum: 0 } },
          ...widths, dcp: size });
        const roles = obj({ prefill: role, decode: role });
        const select = obj({
          nodes: { type: "integer", minimum: 1 },
          pd_router: { enum: ["vllm", "dynamo", "smg", "ascend", "motor"] },
          pd_connector: { enum: Object.keys(strategies?.pd_cluster?.connectors || {}) },
          frontend: { enum: frontends },
          features: keyed({ type: "string" }, { anyOf: [{ type: "boolean" }, { type: "string" }] }, "true/false toggles a feature; a string picks that mode (and turns it on)"),
          dcp: { type: "integer", minimum: 1 },
          kv_offload: { enum: [...kvOffload, ...kvStores, "off", false] },
        });
        const image = { anyOf: [
          { type: "string" },
          obj({ vllm: { type: "string" }, dynamo: { type: "string" }, pip: strings, model_revision: { type: "string" } }),
        ] };
        const routerPort = { type: "integer", minimum: 1, maximum: 65535 };
        // The Coordinator JSON takes precedence over CLI flags. Keep the HTTP
        // listener and the generated PD topology under the renderer's control.
        const coordinator = { ...obj({
          bind: { type: "string", minLength: 1 },
          startup_timeout: { type: "integer", minimum: 1 },
          config: { ...obj({
            api_config: { ...obj({
              coordinator_api_mgmt_port: routerPort,
              coordinator_obs_port: routerPort,
            }), minProperties: 1 },
            inference_workers_config: obj({
              worker_metaserver_base_port: { type: "integer", minimum: 0, maximum: 65532 },
            }, { required: ["worker_metaserver_base_port"] }),
          }), minProperties: 1 },
        }), minProperties: 1 };
        // Reconfigure a companion process, keyed by its id: a feature key,
        // `kv_offload:<option>` or `strategy:<strategy>` (`companions[].feature`).
        const companionOverrides = keyed({ pattern: "^((kv_offload|strategy):)?[a-z0-9][a-z0-9_]*$" }, {
          ...obj({
            command: { type: "string", minLength: 1 },
            description: { type: "string" },
            env: { type: "object", propertyNames: { pattern: "^[A-Za-z_][A-Za-z0-9_]*$" }, additionalProperties: { anyOf: [envValue, { type: "null" }] } },
          }),
          minProperties: 1,
        }, "single_node_* presets: replace a companion's command / description, or add env exports (null drops an inherited one)");
        const point = obj({
          pd_launch: obj(Object.fromEntries(["memcache_storage", "container", "pool_config", "pool_service"]
            .map((field) => [field, pdLaunch.properties[field]])), { minProperties: 1 }),
          shared_node: { type: "boolean" },
          router_port: routerPort,
          coordinator,
          label: { type: "string" },
          concurrency: { type: "integer", minimum: 1 },
          description: { type: "string" },
          default: { type: "boolean" },
          ...delta,
          ...widths,
          roles,
          select,
          image,
          companion_overrides: companionOverrides,
        }, { required: ["label"] });
        return keyed({ pattern: "^[a-z0-9][a-z0-9_]*$" }, obj({
          label: { type: "string" },
          pd_launch: pdLaunch,
          single_engine_pool: obj({
            setup_url: pdLaunch.properties.setup_url,
            memcache_storage: pdLaunch.properties.memcache_storage,
            extra_config: { type: "object", properties: { use_layerwise: { type: "boolean" } },
              propertyNames: { not: { const: "backend" } } },
          }),
          hardware: gpuId,
          strategy: strategyId,
          data_parallel_lb: { const: "internal" },
          shared_node: { type: "boolean" },
          supported_pd_routers: {
            type: "array", minItems: 1, uniqueItems: true, items: { enum: ["ascend", "motor"] },
            description: "Routers qualified for this Huawei Mooncake PD preset, including its default select.pd_router",
          },
          router_port: routerPort,
          coordinator,
          variants: { type: "array", minItems: 1, items: { type: "string" } },
          workload: { type: "string" },
          description: { type: "string" },
          default: { type: "boolean" },
          ...delta,
          ...widths,
          roles,
          select,
          image,
          companion_overrides: companionOverrides,
          points: keyed({ pattern: "^[a-z0-9][a-z0-9_]*$" }, point),
          source: obj({ label: { type: "string" }, href: { type: "string" }, key: { type: "string" }, revision: { type: "string" } }, { required: ["href"] }),
          runbook: { type: "string" },
        }, { required: ["label", "hardware"] }));
      })(),
      // Configuration-scoped guide entries (recipe-context.js): shown below
      // the builder when `when` matches the selection.
      notes: { type: "array", items: obj({ title: { type: "string" }, when, body: { type: "string" } }, { required: ["when", "body"] }) },
      troubleshooting: { type: "array", items: obj({ title: { type: "string" }, when, body: { type: "string" } }, { required: ["title", "body"] }) },
      advanced_options: { type: "array", items: { type: "object" } },
      omni: obj({
        serve_binary: { type: "string" },
        port: { type: "integer" },
        task_label: { type: "string" },
        task_hint: { type: "string" },
        variant_label: { type: "string" },
        variant_hint: { type: "string" },
        task_axes: { type: "array", items: obj({ id: { type: "string" }, label: { type: "string" }, options: { type: "array", items: obj({ id: { type: "string" }, label: { type: "string" } }) } }) },
        tasks: { type: "array", items: omniTask },
      }, { required: ["tasks"] }),
      guide: { type: "string" },
    },
  };
}
