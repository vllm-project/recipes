import { ascendPdRecipe } from "./ascend-pd.mjs";

// Small renderer inputs. The static API builder and the selection tests share these
// presets so they can compare their outputs without assembling a model source.
export function memcachePdPreset(sharedConfig = false) {
  const role = (id, device) => ({
    parallelism: "tp", tp: 1,
    args: ["--kv-transfer-config", JSON.stringify({
      kv_connector: "MooncakeConnectorV2", kv_role: id === "p" ? "kv_producer" : "kv_consumer",
    })],
    env: { MMC_LOCAL_CONFIG_PATH: "$MEMCACHE_CONFIG_DIR/mmc-local" + (sharedConfig ? "" : "-" + id) + ".conf" },
    instances: [{ id, host: "pd0", dp_start: 0, local_dp: 1, devices: [device],
      http_port: 8000 + device, kv_port: 26000 + device, lookup_id: String(device) }],
  });
  return {
    label: "Shared-host Memcache", hardware: "ascend_950dt", strategy: "pd_cluster", variants: ["default"],
    select: { pd_router: "ascend", pd_connector: "mooncake_ascend", kv_offload: "ascend_store_memcache", frontend: "python" },
    roles: { prefill: role("p", 0), decode: role("d", 1) },
    router_port: 9000,
    pd_launch: { hosts: ["pd0"], proxy: { host: "pd0" }, setup_url: "https://example.org/pool-setup",
      stages: [{ start: ["p"], wait: { instance: "p", log_contains: "Started DP Coordinator process" } },
        { start: ["d"], wait: "http_ready" }, { start: ["proxy"] }] },
  };
}

// Representative standalone configurations from the Ascend nightly KV pool cases.
// https://github.com/vllm-project/vllm-ascend/tree/9eccfbff0ccf74c20db677123dc02bcd797a864b/tests/SIT/cases/features/kv_pool
const single = (hardware, tp, backend, extra_config, args) => ({
  label: backend + " TP" + tp, hardware, tp, strategy: "single_node_tp", variants: ["default"],
  select: { kv_offload: "ascend_store_" + backend, frontend: "python" },
  args, single_engine_pool: { setup_url: "https://example.org/pool-setup", extra_config },
});

export function poolRecipe() {
  const recipe = ascendPdRecipe();
  recipe.model.active_parameters = "8B";
  recipe.model.context_length = 8192;
  const hardware = ["ascend_910b", "ascend_910c", "ascend_950dt"];
  recipe.meta.hardware = Object.fromEntries(hardware.map((key) => [key, "supported"]));
  recipe.variants.default.supported_hardware = hardware;
  recipe.compatible_strategies = ["single_node_tp", "single_node_tep", "single_node_dep", "pd_cluster"];
  const mooncake = single("ascend_910b", 8, "mooncake", { lookup_rpc_port: "0", use_layerwise: false },
    ["--enable-expert-parallel", "--no-enable-prefix-caching", "--engram-config", '{"cpu_offload":true,"dp_shared_memory":false}']);
  mooncake.env = { MOONCAKE_CONFIG_PATH: "${MOONCAKE_CONFIG_PATH}" };
  mooncake.points = { dram: { label: "DRAM", default: true },
    ssd: { label: "DRAM + SSD", env: { MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES: "107374182400" } } };
  const memcache = single("ascend_910c", 4, "memcache", { lookup_rpc_port: "1", use_layerwise: false },
    ["--enable-expert-parallel", "--no-enable-prefix-caching", "--data-parallel-size", "4"]);
  const layerwise = single("ascend_910c", 2, "memcache", { lookup_rpc_port: "1", use_layerwise: true },
    ["--enable-prefix-caching", "--mamba-cache-mode", "align"]);
  recipe.variants.layerwise = { ...recipe.variants.default, supported_hardware: ["ascend_910c"] };
  layerwise.variants = ["layerwise"];
  for (const preset of [memcache, layerwise]) {
    preset.env = { MMC_LOCAL_CONFIG_PATH: "${MMC_LOCAL_CONFIG_PATH}" };
    preset.single_engine_pool.memcache_storage = "dram";
  }
  recipe.presets = { pd: memcachePdPreset(), mooncake, memcache, layerwise };
  return recipe;
}
