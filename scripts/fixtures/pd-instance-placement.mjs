import { sharedAscendPdRecipe } from "./ascend-pd.mjs";

const instance = (host, devices, id, port, kvPort, rpcPort) => ({
  host, devices, engine_id: id,
  args: ["--port", String(port), ...(rpcPort ? ["--data-parallel-rpc-port", String(rpcPort)] : [])],
  json_args: { "--kv-transfer-config": { MooncakeConnectorV2: { kv_port: String(kvPort) } } },
});

// A3 3P1D or one 1P1D pair per host, reusing local IDs and ports.
export function placedAscendPdRecipe() {
  const recipe = sharedAscendPdRecipe();
  const preset = recipe.presets.ascend_pd;
  preset.shared_node = false;
  preset.router_port = 8199;
  const { prefill, decode } = preset.roles;
  const role = (env, instances) => ({ parallelism: "tp", tp: 2, env, instances });
  preset.roles = {
    prefill: role(prefill.env, [0, 1, 2].map((i) =>
      instance("a3", [8 + 2 * i, 9 + 2 * i], String(i), 8081 + i, 58010 + 10 * i))),
    decode: role(decode.env, [instance("a3", [14, 15], "7", 8088, 58080)]),
  };
  const perHost = (devices, port, kvPort) => ({
    instances: ["a3", "a3b"].map((host) => instance(host, [...devices], host + "-" + port, port, kvPort)),
  });
  preset.points = {
    single: { label: "One host", default: true },
    split: { label: "Two hosts", roles: { prefill: perHost([0, 1], 8081, 58010), decode: perHost([2, 3, 4, 5], 8088, 58080) } },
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
