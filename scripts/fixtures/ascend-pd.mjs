// Synthetic, public-checkpoint-independent coverage of a single pool per role.
export function ascendPdRecipe() {
  return {
    hf_id: "test/Ascend-PD",
    meta: {
      title: "PD fixture", slug: "pd-fixture", provider: "test", description: "PD regression fixture",
      date_added: "2026-01-01", date_updated: "2026-01-01", tasks: ["text"],
      hardware: { ascend_950dt: "supported" },
    },
    model: { model_id: "test/Ascend-PD", architecture: "moe", parameter_count: "32B", min_vllm_version: "0.23.0", base_args: ["--max-model-len", "1024"] },
    variants: { default: { model_id: "test/Ascend-PD-W8A8", precision: "int8", vram_minimum_gb: 64, supported_hardware: ["ascend_950dt"] } },
    compatible_strategies: ["single_node_tp", "multi_node_dep", "pd_cluster"],
    guide: "Synthetic deployment fixture.",
    features: { spec_decoding: { description: "MTP", args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}'] } },
    presets: {
      ascend_pd: {
        label: "Ascend PD", hardware: "ascend_950dt", strategy: "pd_cluster",
        image: "example/ascend:fixture", select: { pd_router: "ascend", pd_connector: "mooncake_ascend", frontend: "python" },
        roles: {
          prefill: { nodes: 4, parallelism: "tp", pp: 4, remove_args: ["--max-model-len"], json_args: {}, env: { HCCL_IF_IP: "$PREFILL_NODE_1", VLLM_HOST_IP: "$PREFILL_NODE_1" } },
          decode: { nodes: 4, parallelism: "dep", tp: 4, pp: 1, json_args: { "--speculative-config": { num_speculative_tokens: 3 } }, env: { HCCL_IF_IP: "$DECODE_NODE_1", VLLM_HOST_IP: "$DECODE_NODE_1" } },
        },
      },
    },
  };
}

export function sharedAscendPdRecipe(hardware = "ascend_910c") {
  const recipe = ascendPdRecipe();
  recipe.meta.hardware = { [hardware]: "supported" };
  recipe.variants.default.supported_hardware = [hardware];
  const preset = recipe.presets.ascend_pd;
  preset.hardware = hardware;
  preset.shared_node = true;
  const { prefill, decode } = preset.roles;
  delete prefill.nodes;
  delete decode.nodes;
  decode.tp = 2;
  if (hardware === "ascend_950dt") {
    Object.assign(prefill, { parallelism: "dep", tp: 2, pp: 1, data_parallel_lb: "internal",
      args: ["--port", "8088", "--data-parallel-rpc-port", "13388"] });
    Object.assign(decode, { data_parallel_lb: "internal",
      args: ["--port", "8092", "--data-parallel-rpc-port", "13389"] });
  }
  return recipe;
}

export const ascendPdPools = (rank = 0) => ({
  prefill: { nodes: 4, parallelism: "tp", rank },
  decode: { nodes: 4, parallelism: "dep", rank },
});
