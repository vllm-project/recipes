import { poolHttpPorts } from "./ascend-pool-launch.js";

export function poolInstanceDescription(instance) {
  const parts = ["NPU " + instance.devices.join(", "), "DP start " + instance.dp_start, "local DP " + instance.local_dp];
  if (instance.group) parts.push(instance.group + " node rank " + instance.node_rank);
  const ports = poolHttpPorts(instance);
  parts.push(ports.length ? "HTTP " + ports.join(", ") : "Headless");
  return parts.join(" · ");
}

export function poolStages(layout, prefill, decode, router) {
  const targets = new Map([["proxy", { ...router, id: "proxy", role: "proxy" }]]);
  for (const [role, block] of [["prefill", prefill], ["decode", decode]]) {
    for (const node of block.node_commands) {
      for (const instance of node.instances) targets.set(instance.id, { ...instance, role });
    }
  }
  return layout.stages.map((stage, index) => {
    const processes = (stage.start || []).map((id) => targets.get(id));
    let readiness = "";
    if (stage.wait?.log_contains) {
      readiness = "Wait for " + stage.wait.instance + " to log “" + stage.wait.log_contains + "”.";
    } else if (stage.wait) {
      const ready = stage.wait === "http_ready" ? stage.start.filter((id) => !targets.get(id).headless) : stage.wait.http_ready;
      readiness = "Wait for the model API at " + ready.flatMap((id) => {
        const p = targets.get(id);
        if (id === "proxy") return [id + " (" + p.host + ":" + p.port + "/healthcheck)"];
        return poolHttpPorts(p).map((port) => id + " (" + p.host + ":" + port + "/v1/models)");
      }).join(", ") + ".";
    }
    return { number: index + 1, processes, readiness };
  });
}
