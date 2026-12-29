import { ascendPdRecipe } from "./ascend-pd.mjs";

const instance = (host, devices, id, port, kvPort, rpcPort) => ({
  host, devices, engine_id: id,
  args: ["--port", String(port), ...(rpcPort ? ["--data-parallel-rpc-port", String(rpcPort)] : [])],
  json_args: { "--kv-transfer-config": { MooncakeConnectorV2: { kv_port: String(kvPort) } } },
});

// Three TP2 Prefills and one TP2 Decode on one Atlas A3. The second
// point reuses device IDs on different hosts and replaces both lists.
export function placedAscendPdRecipe() {
  const recipe = ascendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  recipe.meta.hardware = { ascend_910c: "supported" };
  recipe.variants.default.supported_hardware = ["ascend_910c"];
  preset.hardware = "ascend_910c";
  preset.router_port = 8199;
  const { prefill, decode } = preset.roles;
  const layout = { nodes: 1, parallelism: "tp", tp: 2, pp: 1 };
  preset.roles = {
    prefill: { ...layout, env: prefill.env, instances: [
      instance("a3", [8, 9], "0", 8081, 58010),
      instance("a3", [10, 11], "1", 8082, 58020),
      instance("a3", [12, 13], "2", 8083, 58030),
    ] },
    decode: { ...layout, env: decode.env, instances: [instance("a3", [14, 15], "7", 8088, 58080)] },
  };
  preset.points = {
    single: { label: "One host", default: true },
    split: { label: "Two hosts", roles: {
      prefill: { instances: [instance("a3", [8, 9], "0", 8081, 58010), instance("a3b", [8, 9], "1", 8082, 58020)] },
      decode: { instances: [instance("a3b", [14, 15], "7", 8088, 58080)] },
    } },
  };
  return recipe;
}

// One HTTP endpoint per internally balanced DP2 Decode group.
export function placedDpAscendPdRecipe() {
  const recipe = placedAscendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  const first = instance("a3", [4, 5], "d0", 8200, 36400, 13345);
  const second = instance("a3", [6, 7], "d1", 8210, 36500, 13445);
  Object.assign(preset.roles.prefill, {
    tp: 1, dp: 1,
    instances: [0, 1, 2, 3].map((i) => instance("a3", [i], `p${i}`, 8100 + 10 * i, 36000 + 100 * i)),
  });
  Object.assign(preset.roles.decode, {
    parallelism: "dep", tp: 1, dp: 2, data_parallel_lb: "internal", instances: [first],
  });
  preset.points = {
    one_decode: { label: "One Decode", default: true },
    two_decode: { label: "Two Decodes", roles: { decode: { instances: [first, second] } } },
  };
  return recipe;
}
