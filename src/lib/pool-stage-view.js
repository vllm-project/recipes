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
  if (!layout.stages) return [{ processes: workers, hint: "" }, { processes: [proxy], hint: "" }];

  const byId = new Map([...workers, proxy].map((p) => [p.id, p]));
  const groups = [];
  let prerequisites = [];
  for (const { start = [], wait } of layout.stages) {
    const processes = start.map((id) => byId.get(id));
    if (processes.length) {
      const hint = prerequisites.length ? prerequisites.join(" ")
        : processes.length > 1 ? `Start the ${roleNames(processes)} workers in this group together.` : "";
      groups.push({ processes, hint });
      prerequisites = [];
    }
    if (wait?.log_contains) {
      prerequisites.push(`Wait for ${wait.instance} to log “${wait.log_contains}”.`);
    } else if (wait) {
      const serving = wait === "http_ready" ? processes.filter((p) => !p.headless) : wait.http_ready.map((id) => byId.get(id));
      const target = serving.length === 1 ? `${serving[0].role} (${serving[0].id})` : roleNames(serving);
      prerequisites.push(`Wait for the ${target} HTTP endpoints to be ready.`);
    }
  }
  return groups;
}
