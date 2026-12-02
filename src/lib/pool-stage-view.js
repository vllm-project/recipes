// Present the authored order using the same resolved processes as the P/D command card.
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
      const ready = stage.wait === "http_ready" ? stage.start : stage.wait.http_ready;
      readiness = "Wait for the model API at " + ready.map((id) => {
        const p = targets.get(id);
        return id + " (" + p.host + ":" + (p.http_port || p.port) + "/v1/models)";
      }).join(", ") + ".";
    }
    return { number: index + 1, processes, readiness };
  });
}
