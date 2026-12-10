import { poolHttpPorts } from "./ascend-pool-launch.js";

export function poolInstanceDescription(instance) {
  const parts = ["NPU " + instance.devices.join(", "), "DP start " + instance.dp_start, "local DP " + instance.local_dp];
  if (instance.group) parts.push(instance.group + " node rank " + instance.node_rank);
  const ports = poolHttpPorts(instance);
  parts.push(ports.length ? "HTTP " + ports.join(", ") : "Headless");
  return parts.join(" · ");
}

function roleNames(processes) {
  return [...new Set(processes.map((p) => p.role))].join(" and ");
}

export function poolLaunchGroups(layout, prefill, decode, router) {
  const workers = [...prefill.node_commands, ...decode.node_commands].flatMap((node) => node.instances);
  const proxy = { ...router, id: "proxy", role: "proxy" };
  const stages = layout.stages || [{ start: workers.map((p) => p.id) }, { start: ["proxy"] }];

  const byId = new Map([...workers, proxy].map((p) => [p.id, p]));
  const groups = [];
  for (const { start = [], wait } of stages) {
    const processes = start.map((id) => byId.get(id));
    if (processes.length) {
      const hint = layout.stages && processes.length > 1 ? `Start the ${roleNames(processes)} workers in this group together.` : "";
      groups.push({ processes, hint, waits: [] });
    }
    if (wait?.log_contains) {
      groups.at(-1).waits.push(`Wait for ${wait.instance} to log “${wait.log_contains}”.`);
    } else if (wait) {
      const serving = wait === "http_ready" ? processes.filter((p) => !p.headless) : wait.http_ready.map((id) => byId.get(id));
      const target = serving.length === 1 ? `${serving[0].role} (${serving[0].id})` : roleNames(serving);
      groups.at(-1).waits.push(`Wait for the ${target} HTTP endpoints to be ready.`);
    }
  }
  return groups;
}

// Keep the role tabs and host/instance pickers, but only offer processes
// started in this stage. Roles started together share a step number.
export function poolStageTabs(layout, result) {
  const groups = poolLaunchGroups(layout, result.prefill, result.decode, result.router);
  return groups.flatMap((group, index) => {
    const roles = [...new Set(group.processes.map((p) => p.role))];
    return roles.map((role) => {
      const stage = { id: `${role}-${index}`, role, stageIndex: index, hint: group.hint, waits: group.waits };
      if (role === "proxy") return { ...stage, label: result.router.label || "Router", isRouter: true, command: result.router.command };
      const meta = result[role];
      const members = group.processes.filter((p) => p.role === role);
      const nodes = [...new Set(members.map((p) => p.host))].map((host) => ({
        host, node_rank: meta.node_commands.find((node) => node.host === host).node_rank,
        instances: members.filter((p) => p.host === host),
      }));
      const repeated = groups.some((other) => other !== group && other.processes.some((p) => p.role === role));
      const suffix = repeated && nodes.length === 1 ? ` · ${nodes[0].host}` : "";
      return { ...stage, label: (role === "prefill" ? "Prefill" : "Decode") + suffix, meta, nodes };
    });
  });
}
