// Markdown rendering of one recipe selection — what `/<hf_id>.md?<query>`
// serves, for AI assistants and agents. The rendered command leads and is
// marked authoritative; the guide comes last as background, since its
// hand-written examples may target another configuration.

import { FALLBACK_FRONTEND, maxVersion, hardwareInstall, hwPipOverride, isFeatureSupportedOnHardware, isPipInstallAvailable, pdPoolModes, resolveInstall } from "./command-synthesis.js";
import { whenMatches } from "./recipe-context.js";
import { pdHostVariable, pdNodeHost } from "./pd-instances.js";
import { SELECTION_PARAMS, defaultFeaturesFor, synthesizeInstall } from "./recipe-render.js";
import { envToExports } from "./env-format.js";
import { formatInstanceTopology } from "./instance-topology.js";
import { presetLinkQuery } from "./selection-params.js";
import { brandsLabel, derivedVariantInfo, recipeCoverage } from "./recipe-coverage.js";
import { poolConfigView, poolProcessDescription, poolLaunchGroups } from "./pool-stage-view.js";

const fence = (code, lang = "bash") => {
  const ticks = /```/.test(code) ? "````" : "```";
  return `${ticks}${lang}\n${code.trimEnd()}\n${ticks}`;
};

const withEnv = (env, command, quoteEnv = false) => [envToExports(env, quoteEnv), command].filter(Boolean).join("\n");

function labelVariant(recipe, key) {
  const v = recipe.variants?.[key] || {};
  return v.label || (v.precision || key).toUpperCase();
}

function labelFeature(recipe, key) {
  return recipe.features?.[key]?.label || key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

function configLine(recipe, resolved, strategies) {
  const { selection, hwProfile, rendering } = resolved;
  const hw = `${hwProfile.gpu_count && !rendering?.pd_placement ? `${hwProfile.gpu_count}× ` : ""}${hwProfile.display_name || selection.hardware}`;
  const parts = [`hardware \`${selection.hardware}\` (${hw})`];
  if (!resolved.omni) {
    parts.push(`strategy \`${selection.strategy}\` (${strategies[selection.strategy]?.display_name || selection.strategy})`);
    if (rendering?.deploy_type === "multi_node" || rendering?.deploy_type === "kv_store_lb") parts.push(`${rendering.node_count} node${rendering.node_count === 1 ? "" : "s"}${rendering.deploy_type === "kv_store_lb" ? " per instance" : ""}`);
    if (rendering?.pd_placement) {
      const { instance_count, device_count } = rendering.pd_placement;
      parts.push(`${rendering.node_count} physical host${rendering.node_count === 1 ? "" : "s"}`,
        `${instance_count} instances (${rendering.prefill.instances.length} Prefill, ${rendering.decode.instances.length} Decode)`,
        `${device_count} assigned devices`);
    } else if (rendering?.prefill?.instances || rendering?.decode?.instances) parts.push(`${rendering.node_count} nodes total`);
  }
  parts.push(`variant \`${selection.variant}\` (${labelVariant(recipe, selection.variant)})`);
  if (selection.task) parts.push(`task \`${selection.task}\``);
  if (selection.features && resolved.options.features.length) {
    parts.push(`features ${selection.features.map((f) => `\`${f}\``).join(", ") || "none"}`);
  }
  if (selection.kv_offload) parts.push(`KV offload \`${selection.kv_offload}\``);
  if (selection.pd_router && selection.pd_router !== "vllm") parts.push(`PD router \`${selection.pd_router}\``);
  if (selection.preset) parts.push(`preset \`${selection.preset}\`${selection.point ? ` at point \`${selection.point}\`` : ""}`);
  if (selection.frontend && selection.frontend !== FALLBACK_FRONTEND) parts.push(`frontend \`${selection.frontend}\``);
  return parts.join(" · ");
}

function serveSection(r) {
  const out = [];
  if (r.instance_topology) out.push(formatInstanceTopology(r.instance_topology), "");
  else if (r.pcp > 1) out.push(`Tensor parallel size ${r.tp} · Prefill context parallel size ${r.pcp}.`, "");
  const dockerNote = (cmd) => cmd ? ["", "Docker equivalent:", "", fence(cmd)] : [];
  if (r.deploy_type === "multi_node") {
    const workers = r.worker_commands || [r.worker_command];
    out.push(`Run one command per node: the head (node rank 0) plus ${workers.length} worker${workers.length === 1 ? "" : "s"}. Each node's command differs — don't replay one on every node.`);
    out.push("", "### Head (node 0)", "", fence(withEnv(r.env, r.head_command)));
    workers.forEach((cmd, i) => out.push("", `### Node ${i + 1}`, "", fence(withEnv(r.env, cmd))));
    out.push(...dockerNote(r.head_docker_command && `# Head\n${r.head_docker_command}`));
    return out;
  }
  if (r.deploy_type === "pd_cluster") {
    if (r.pd_launch) {
      const { container, config = [], service = [] } = r.pd_launch.steps || {};
      const containers = (container?.hosts || []).filter((host) => host.command);
      if (r.pd_launch.pool_mode) out.push(r.pd_launch.pool_mode === "new"
        ? "Prepare the configuration files for the selected Memcache deployment."
        : "Connect to the existing Memcache pool using its approved LocalService files and running endpoints.", "");
      out.push(containers.length
        ? "Start one container on each host. The remaining steps run inside those containers, in a separate shell for each process."
        : "Use a separate shell for each process in the prepared containers.");
      for (const host of containers) out.push("", `### Container on ${host.host} (on the host)`, "", fence(host.command));
      for (const step of config) {
        const view = poolConfigView(step);
        out.push("", `### Pool config: ${step.label} on ${step.host}`, "",
          ...(step.warning ? [`**${step.warning}**`, ""] : []),
          view.description, "", fence(view.text, view.language));
        if (step.memcache_template) out.push("", `<details><summary>${view.helper} (optional)</summary>`,
          "", fence(step.command), "", "</details>");
      }
      for (const step of service) out.push("", `### ${step.label} on ${step.host}`, "",
        ...(step.description ? [step.description, ""] : []), fence(step.command));
      for (const { processes, hint, waits } of poolLaunchGroups(r.pd_launch, r.prefill, r.decode, r.router)) {
        for (const p of processes) {
          const label = p.role === "proxy" ? (r.router.label || "Router")
            : (p.role === "prefill" ? "Prefill" : "Decode") + (p.id === p.host ? "" : " · " + p.id);
          out.push("", `### ${label} on ${p.host}`, "");
          if (p === processes[0] && hint) out.push(hint, "");
          if (p.devices) out.push(poolProcessDescription(p), "");
          out.push(fence(p.command));
        }
        for (const wait of waits) out.push("", wait);
      }
      return out;
    }
    const mc = r.mooncake;
    out.push(`Disaggregated prefill/decode${r.pd_connector ? ` (KV transfer: \`${r.pd_connector}\`)` : ""}. ${mc || r.infra ? "Start in this order" : "Start both pools, then the router"}.`);
    if (r.shared_node) out.push("", "Run Prefill and Decode in separate shells on the same host, `$PD_WORKER_HOST`.");
    if (r.pd_placement) {
      out.push("", "Run each instance in a separate shell on its assigned host. Export each host's service IP in all worker and router shells.", "");
      for (const host of r.pd_placement.hosts) out.push(`- Host \`${host}\` uses \`$${pdHostVariable(host)}\`.`);
    }
    const step = (title, description, command) => {
      out.push("", `### ${title}`, "");
      if (description) out.push(description, "");
      out.push(fence(command));
    };
    if (mc) {
      if (mc.install) out.push("", "Mooncake on every prefill/decode node:", "", fence(mc.install));
      step("Mooncake config (on every prefill/decode node)", mc.configNote,
        [`cat > $MOONCAKE_CONFIG_PATH <<EOF\n${JSON.stringify(mc.config, null, 2)}\nEOF`,
          mc.store?.config && `cat > $MOONCAKE_STORE_CONFIG_PATH <<EOF\n${JSON.stringify(mc.store.config, null, 2)}\nEOF`].filter(Boolean).join("\n\n"));
      step("Mooncake master", mc.master.description, mc.master.command);
      if (mc.store) step("Mooncake store", mc.store.description, mc.store.command);
    }
    if (r.infra) step(r.infra.label || "Control plane", r.infra.description, r.infra.command);
    for (const i of r.orchestrator_install || []) out.push("", i.note ? `${i.note}:` : "Install:", "", fence(i.command));
    if (r.worker_install) out.push("", "On every prefill/decode node:", "", fence(r.worker_install));
    for (const role of ["prefill", "decode"]) {
      const p = r[role];
      if (!p?.command) continue;
      out.push("", `### ${role === "prefill" ? "Prefill" : "Decode"}`);
      if (!r.pd_placement) {
        out.push("", r.shared_node ? `Local devices: ${p.devices.join(", ")}.`
          : "Run each command on its named node. Ranks differ; do not repeat one command on every node.");
        if (!r.shared_node && p.devices) out.push("", `Devices on each ${role} node: ${p.devices.join(", ")}.`);
      }
      if (p.instance_topology) {
        out.push("", `${formatInstanceTopology(p.instance_topology)} · ${p.instance_topology.nodesPerReplica} node(s) per replica.`);
      } else if (r.prefill.pcp > 1) {
        const ranks = p.parallelism === "dep" ? ` (${p.dpLocal} local ranks per node)` : "";
        out.push("", `TP ${p.tp}${p.pp > 1 ? ` · PP ${p.pp}` : ""} · PCP ${p.pcp} · DP ${p.dpSize}${ranks}.`);
      }
      const groups = p.instances ?? [{ instance_index: 0, node_commands: p.node_commands || [{ ...p, node_rank: p.currentNode ?? 0 }] }];
      for (const group of groups) {
        if (p.instances) {
          const id = group.engine_id == null ? "" : ` · engine_id ${JSON.stringify(group.engine_id)}`;
          const placement = r.pd_placement ? ` · host \`${group.host}\` · devices ${group.devices.join(", ")}` : "";
          out.push("", `#### Instance ${group.instance_index + 1}${id}${placement}`);
        }
        for (const node of group.node_commands) {
          if (!r.shared_node && !r.pd_placement) {
            const host = pdNodeHost(role, { nodes: p.nodes, currentInstance: group.instance_index }, node.node_rank);
            out.push("", `${p.instances ? "#####" : "####"} ${host} (node rank ${node.node_rank})`);
          }
          out.push("", fence(withEnv(node.env, node.command, !!(r.prefill.instances || r.decode.instances))), ...dockerNote(node.docker_command));
        }
      }
    }
    const defaultPort = r.router?.port === undefined ? "" : 'export ROUTER_PORT="${ROUTER_PORT:-' + r.router.port + '}"\n';
    if (r.router?.command) {
      out.push("", `### ${r.router.label || "Router"}`, "");
      if (r.router.install && !(r.orchestrator_install || []).some((i) => i.command === r.router.install)) out.push(fence(r.router.install), "");
      const command = withEnv(r.router.env, r.router.command);
      out.push(fence(defaultPort + command));
      if (r.pd_placement && r.router.dockerCommand) out.push(...dockerNote(defaultPort + r.router.dockerCommand));
    }
    if (r.registration) step(r.registration.label || "Register workers", r.registration.description, defaultPort + r.registration.command);
    return out;
  }
  if (r.deploy_type === "kv_store_lb") {
    out.push(`Mooncake KV store around ${r.instances ?? 1} vLLM instance${r.instances === 1 ? "" : "s"}, each running \`${r.serving_strategy}\`. Start in this order.`);
    let step = 1;
    out.push("", `### ${step++}. Mooncake master`, "", fence(r.master?.command || ""));
    if (r.store?.command) out.push("", `### ${step++}. Mooncake store`, "", fence(r.store.command));
    if (r.mooncake_config) {
      out.push("", `### ${step++}. Mooncake config (on every vLLM node)`, "");
      if (r.mooncake_config_note) out.push(r.mooncake_config_note, "");
      out.push(fence(`cat > $MOONCAKE_CONFIG_PATH <<EOF\n${JSON.stringify(r.mooncake_config, null, 2)}\nEOF`));
    }
    out.push("", `### ${step++}. vLLM instance${r.vllm_worker_commands?.length ? " (head)" : ""}`, "");
    if (r.vllm_install) out.push(fence(r.vllm_install), "");
    out.push(fence(withEnv(r.env, r.vllm_command)));
    (r.vllm_worker_commands || []).forEach((cmd, i) => out.push("", `#### Instance node ${i + 1}`, "", fence(withEnv(r.env, cmd))));
    if (r.router?.command && (r.instances ?? 1) > 1) out.push("", `### ${step++}. Router`, "", fence(r.router.command));
    return out;
  }
  out.push(fence(r.single_engine_pool ? r.command : [envToExports(r.env), r.setup, r.command].filter(Boolean).join("\n")));
  for (const c of r.companions || []) {
    out.push("", `### ${c.label}${c.after ? " (start after vLLM)" : ""}`, "");
    if (c.description) out.push(c.description, "");
    out.push(fence(c.command));
  }
  out.push(...dockerNote(r.docker_command));
  return out;
}

function installSection(recipe, resolved, taxonomy) {
  const { hwProfile, rendering, selection } = resolved;
  const variant = recipe.variants?.[selection?.variant] || {};
  const out = [];
  const min = maxVersion(recipe.model?.min_vllm_version, variant.min_vllm_version);
  const nightly = variant.nightly_required || recipe.model?.nightly_required;
  const hwInstall = hardwareInstall(recipe, variant, hwProfile, selection?.hardware);
  const hwPip = hwPipOverride(hwInstall);
  const hub = taxonomy?.model_hubs?.[rendering?.hub];
  if (hub && rendering.hub !== "huggingface" && rendering.checkpoint_url) {
    out.push(`Checkpoint: [${hub.label}](${rendering.checkpoint_url}).`, "");
    if (hub.note) out.push(hub.note, "");
  }
  if (hwPip) {
    // This hardware's own install: the recipe's vLLM floor describes the stock one.
    if (hwPip.note) out.push(hwPip.note, "");
    out.push(fence(hwPip.command), "");
  } else if (rendering?.docker_vllm_version) out.push(`Docker build: vLLM ${rendering.docker_vllm_version}.`, "");
  else if (min) out.push(`Requires vLLM >= ${min}${nightly && hwInstall?.pip !== false ? " (not released yet — nightly wheel)" : ""}.`, "");
  const install = synthesizeInstall(recipe, variant);
  if (!hwPip && (hwProfile.brand === "NVIDIA" || resolveInstall(recipe, variant).pip?.command) && install?.pip && isPipInstallAvailable(recipe, variant, hwProfile, selection?.hardware)) {
    if (install.pip.note) out.push(install.pip.note, "");
    out.push(fence(install.pip.command), "");
  }
  if (rendering?.hub_install) out.push(`${rendering.hub_install.note} (pip):`, "", fence(rendering.hub_install.command), "");
  if (rendering?.docker_image) {
    if (hwInstall?.docker?.note) out.push(hwInstall.docker.note, "");
    out.push(`Docker image: \`${rendering.docker_image}\``, "");
  }
  const deps = (recipe.dependencies || []).filter((d) => {
    if (!d.brand) return true;
    return (Array.isArray(d.brand) ? d.brand : [d.brand]).includes(hwProfile.brand);
  });
  if (deps.length) {
    out.push("Extra dependencies:", "");
    for (const d of deps) {
      out.push(`- ${d.note || "Dependency"}${d.optional ? " (optional)" : ""}`, "", fence(d.command), "");
    }
  }
  const kvInstall = rendering?.kv_offload_install || [];
  if (kvInstall.length) {
    out.push("Required by the selected KV Offload option:", "");
    for (const s of kvInstall) out.push(`- ${s.note || "Install"}`, "", fence(s.command), "");
  }
  return out;
}

function contextEntries(recipe, resolved, kind, hardwareProfiles) {
  const { selection, hwProfile } = resolved;
  // A feature unsupported on this hardware emits nothing, so it isn't on here.
  const features = selection.features?.filter((f) => isFeatureSupportedOnHardware(recipe.features?.[f], hwProfile, selection.hardware));
  const sel = { hwId: selection.hardware, strategy: selection.strategy, variant: selection.variant, features };
  return (recipe[kind] || []).filter((e) => whenMatches(e.when, sel, hardwareProfiles));
}

// Nest the guide under "## Guide": every heading one level down, leaving
// fenced code (where `# ` is a shell comment) alone.
function demoteHeadings(md) {
  let fenceMark = null;
  return md.split("\n").map((line) => {
    const f = line.match(/^\s*(`{3,}|~{3,})/);
    if (f) {
      if (!fenceMark) fenceMark = f[1];
      else if (f[1][0] === fenceMark[0] && f[1].length >= fenceMark.length) fenceMark = null;
      return line;
    }
    return !fenceMark && /^#{1,5} /.test(line) ? `#${line}` : line;
  }).join("\n");
}

// Page-only anchors are dead links here: `#preset-<key>` (another preset's
// card) points to that preset's Markdown, `#issue-<slug>` to the page. Other
// anchors name headings this document carries too.
function pageLinks(md, recipe, origin) {
  return md.replace(/\]\(#((preset|issue)-[^)\s]+)\)/g, (_, id, kind) => {
    const key = kind === "preset" ? id.slice(7) : null;
    return recipe.presets?.[key]
      ? `](${origin}/${recipe.hf_id}.md?${presetLinkQuery(key, recipe.presets[key])})`
      : `](${origin}/${recipe.hf_id}#${id})`;
  });
}

const selectText = (sel) => Object.entries(sel || {}).flatMap(([k, v]) =>
  k === "features" && v && typeof v === "object"
    ? Object.entries(v).map(([f, on]) => `\`${f}\` ${on === false ? "off" : on === true ? "on" : `on (\`${on}\` mode)`}`)
    : [`\`${k}=${v === false ? "off" : v}\``]);

function imageLines(image) {
  if (!image) return [];
  const img = typeof image === "string" ? { vllm: image } : image;
  return [
    img.vllm && `- vLLM image: \`${img.vllm}\` (the Docker command above uses it)`,
    img.dynamo && `- Dynamo: \`${img.dynamo}\``,
    ...(img.pip || []).map((p) => `- pip: \`${p}\``),
    img.model_revision && `- Model revision: \`${img.model_revision}\``,
  ].filter(Boolean);
}

// The active tuned preset, as its card in the Presets tab shows it: what it
// is, its evidence, what it pins and implies, its points, and the runbook.
// Every tuned preset with the query that selects it — across all hardware, so
// a lane on another GPU is discoverable from any configuration.
function presetOptions(recipe, strategies) {
  const presets = Object.entries(recipe.presets || {});
  if (!presets.length) return [];
  return [
    "- `preset`: a tuned, evidence-backed configuration (`baseline` opts out of a default one). Each sets its own hardware and strategy:",
    ...presets.map(([k, p]) => `  - \`${k}\` — ${p.label || k} (${[p.hardware, p.strategy && (strategies[p.strategy]?.short_label || p.strategy), p.workload, p.default ? "default" : "opt-in"].filter(Boolean).join(" · ")}): \`${presetLinkQuery(k, p)}\``),
  ];
}

function pdOptions(recipe, resolved, strategies) {
  if (!resolved.options.strategies.includes("pd_cluster")) return [];
  if (resolved.rendering?.pd_launch) return [
    "- This pool preset fixes the physical hosts, devices, role sizes, Ascend proxy, and transfer connector.",
    ...(resolved.rendering.pd_launch.can_create_pool ? ["- `pool_mode=existing` checks an existing Memcache pool. `pool_mode=new` prepares fresh configurations for the selected deployment."] : []),
    "- `prefill_rank` and `decode_rank` select the displayed role node. `node_commands[]` includes all hosts and their processes.",
  ];
  if (resolved.rendering?.pd_placement) return [
    "- This preset fixes the hosts, devices and parallelism. Each instance runs on one host at node rank zero.",
    "- Use `prefill_instance` and `decode_instance` to select a zero-based service index in each role. `instances[].node_commands[]` includes all launches.",
    `- This preset uses \`pd_router=${resolved.rendering.pd_router}\` and \`pd_connector=${resolved.rendering.pd_connector}\`.`,
  ];
  const pd = strategies.pd_cluster;
  const routers = ["vllm", ...["dynamo", "smg", "ascend"].filter((key) => pd?.[key])];
  const values = (keys) => keys.map((key) => `\`${key}\``).join(", ");
  const hasInstances = resolved.rendering?.prefill?.instances || resolved.rendering?.decode?.instances;
  return [
    resolved.rendering?.shared_node
      ? "- This preset fixes both pools to one shared node, with node rank zero for each role."
      : hasInstances ? "- `prefill_nodes`, `decode_nodes`: dedicated nodes per instance in each role."
      : "- `prefill_nodes`, `decode_nodes`: dedicated node counts for each pool under `strategy=pd_cluster`.",
    `- \`prefill_mode\`, \`decode_mode\`: ${values(pdPoolModes(recipe))}.`,
    ...(hasInstances ? [
      "- `prefill_instance`, `decode_instance`: zero-based instance index in the preset's role list. `instances[].node_commands[]` includes every instance and node.",
      "- `prefill_rank`, `decode_rank`: zero-based node index within the selected instance. `node_commands[]` includes that instance's nodes.",
    ] : ["- `prefill_rank`, `decode_rank`: zero-based node indices (`0` to the pool's node count minus one). These select the singular command; `node_commands[]` always includes every node."]),
    ...(hasInstances ? [
      `- This preset uses \`pd_router=${resolved.rendering.pd_router}\` and \`pd_connector=${resolved.rendering.pd_connector}\` for its instance lists.`,
    ] : [
      `- \`pd_router\`: ${values(routers)}. Hardware and pool compatibility applies.`,
      `- \`pd_connector\`: ${values(Object.keys(pd?.connectors || {}))}. Select independently of the router; catalog hardware/router compatibility still applies.`,
    ]),
  ];
}

function presetSection(recipe, rendering, strategies, origin) {
  const key = rendering?.preset;
  const p = key && recipe.presets?.[key];
  if (!p) return [];
  const out = [`## Tuned preset: ${p.label || key}`, ""];
  if (p.description) out.push(p.description.trim(), "");
  const scope = [`hardware \`${p.hardware}\``];
  if (p.strategy) scope.push(`strategy \`${p.strategy}\` (${strategies[p.strategy]?.display_name || p.strategy})`);
  if (p.variants?.length) scope.push(`variants ${p.variants.map((v) => `\`${v}\``).join(", ")}`);
  out.push(
    `- Key: \`${key}\` · ${p.default ? "applied by default on this hardware and strategy (\`preset=baseline\` drops it)" : "opt-in"}`,
    `- Qualified on: ${scope.join(" · ")}`,
  );
  if (p.workload) out.push(`- Workload: ${p.workload}`);
  if (p.source) {
    const extra = [p.source.key && `lane \`${p.source.key}\``, p.source.revision && `revision \`${String(p.source.revision).slice(0, 12)}\``].filter(Boolean);
    out.push(`- Source: ${p.source.href ? `[${p.source.label || p.source.href}](${p.source.href})` : p.source.label}${extra.length ? ` (${extra.join(", ")})` : ""}`);
  }
  out.push(...imageLines(p.image));
  const implied = selectText(p.select);
  if (implied.length) out.push(`- Builder choices it implies (already in the command above): ${implied.join(", ")}`);
  out.push(`- Every point rendered as JSON: ${origin}/${recipe.hf_id}/presets/${key}.json`, "");

  const points = Object.entries(p.points || {});
  if (points.length) {
    const byConcurrency = points.every(([, pt]) => pt.concurrency != null);
    const active = rendering.preset_point;
    out.push(`### ${byConcurrency ? "Concurrency points" : "Points"}`, "",
      `Each point is a delta on the preset; select one with \`point=<key>\`.`, "",
      `| Point | ${byConcurrency ? "Concurrency | " : ""}Select |`,
      `|---|${byConcurrency ? "---|" : ""}---|`);
    const defaultPoint = (points.find(([, pt]) => pt.default) || points[0])[0];
    for (const [pk, pt] of points) {
      const mark = [pk === active && "**in use**", pk === defaultPoint && "default"].filter(Boolean).join(", ");
      out.push(`| ${pt.label || pk}${mark ? ` (${mark})` : ""}${pt.description ? ` — ${pt.description.replace(/\s+/g, " ").trim()}` : ""} | ${byConcurrency ? `${pt.concurrency} | ` : ""}\`point=${pk}\` |`);
    }
    out.push("");
  }
  if (p.runbook?.trim()) out.push("### Runbook", "", pageLinks(demoteHeadings(demoteHeadings(p.runbook.trim())), recipe, origin), "");
  return out;
}

// resolved: resolveSelection's result; urls: { page, md, json } (absolute).
// A recipe covering only some brands: tell the reader the others are unknown
// (not confirmed unsupported), and where to contribute them.
function coverageLines(recipe, taxonomy) {
  const c = recipeCoverage(recipe, taxonomy);
  if (!c) return [];
  return [
    `> **Coverage:** this recipe covers only ${brandsLabel(c.brands)} hardware${c.owner ? ` (maintained in ${c.owner})` : ""}. It has no ${brandsLabel(c.missing_brands)} configuration, so it doesn't say whether vLLM runs the model there.`,
    `> Contribute ${brandsLabel(c.missing_brands)} support: ${c.contribute_url}`,
    "",
  ];
}

// A generic variant the assembler derived for other hardware: unverified.
function derivedLines(recipe, resolved) {
  const d = derivedVariantInfo(recipe, resolved.selection?.variant);
  if (!d) return [];
  return [
    `> **Derived:** this command serves the checkpoint of the \`${d.from_variant}\` variant with vLLM's defaults. It was derived from the ${d.owner || d.source} recipe, which covers other hardware, and hasn't been verified on this hardware.`,
    "",
  ];
}

export function selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls }) {
  if (resolved.error) {
    const { code, message, hardware, supported_variants } = resolved.error;
    return [
      `# ${recipe.hf_id} — unsupported selection`, "",
      `    ${code}: ${message.replace(/\s+/g, " ")}`, "",
      ...(supported_variants.length ? [`Supported variants on \`${hardware}\`: ${supported_variants.map((v) => `\`${v}\``).join(", ")}.`, ""] : []),
      `[Choose a different configuration](${urls.page})`, "",
    ].join("\n");
  }
  const { rendering, options, selection } = resolved;
  const pool = rendering?.pd_launch || rendering?.single_engine_pool;
  const poolSetupUrl = pool?.setup_url || taxonomy.kv_offload?.[rendering?.kv_offload]?.docs_url;
  const hardwareProfiles = taxonomy.hardware_profiles || {};
  const origin = new URL(urls.page).origin;
  const defaultFeatures = defaultFeaturesFor(recipe, selection.hardware, selection.variant);
  const lines = [
    `# ${recipe.hf_id} — vLLM serving recipe`,
    "",
    recipe.meta?.description ? `> ${recipe.meta.description.replace(/\s+/g, " ").trim()}` : null,
    recipe.meta?.description ? "" : null,
    ...coverageLines(recipe, taxonomy),
    ...derivedLines(recipe, resolved),
    `Configuration: ${configLine(recipe, resolved, strategies)}`,
    "",
    ...(selection.adjusted?.length ? [
      ...selection.adjusted.map(({ param, requested, reason, used }) => {
        const replacement = used == null ? "." : `; rendered \`${used}\` instead.`;
        return `> **Note:** requested \`${param}=${requested}\` is ${reason}${replacement}`;
      }),
      "",
    ] : []),
    `- Interactive page: ${urls.page}`,
    `- This configuration as JSON: ${urls.json}`,
    "",
    "The commands below were rendered for exactly this configuration and take precedence over any example in the guide.",
    "",
    "## Other configurations",
    "",
    recipe.meta?.supported_variants?.[selection.hardware]
      ? "Use a listed variant for this hardware. An unsupported variant or a preset that excludes the requested hardware or variant returns HTTP 422."
      : `Change the query string (the same parameters as the page URL) and fetch this URL again. Unknown or incompatible values fall back to the recipe default, so check the Configuration line.`,
    "",
    `- \`hardware\`: ${options.hardware.map((h) => `\`${h}\``).join(", ")}`,
    `- \`variant\`: ${options.variants.map((v) => `\`${v}\``).join(", ")}`,
    options.strategies.length ? `- \`strategy\`: ${options.strategies.map((s) => `\`${s}\``).join(", ")} (multi-node strategies also need \`nodes=<n>\`)` : null,
    options.tasks?.length ? `- \`task\`: ${options.tasks.map((t) => `\`${t}\``).join(", ")}` : null,
    options.features.length ? `- \`features\`: comma-separated list of ${options.features.map((f) => `\`${f}\``).join(", ")} (default: ${defaultFeatures.map((f) => `\`${f}\``).join(", ") || "none"}). Use \`features=none\` to turn them all off.` : null,
    ...pdOptions(recipe, resolved, strategies),
    ...presetOptions(recipe, strategies),
    "",
    "## Install",
    "",
    ...(pool ? [rendering.pd_launch?.steps?.container?.hosts?.some((host) => host.command)
      ? "Start the container on each host as shown under Serve, then continue with the pool configuration and service."
      : "Run the serve command in the prepared container" + (rendering.docker_image ? " using `" + rendering.docker_image + "`" : "") + ".",
      ...(poolSetupUrl ? ["", "[Pool setup guide](<" + poolSetupUrl + ">)"] : []), ""] :
      installSection(recipe, resolved, taxonomy)),
    "## Serve",
    "",
  ].filter((l) => l !== null);

  if (!rendering) {
    lines.push("This configuration couldn't be rendered. Try another `hardware` or `strategy`.", "");
  } else if (resolved.omni) {
    lines.push("vLLM-Omni recipe — the generation endpoints and request examples are in the guide below.", "", fence(withEnv(rendering.env, rendering.command)), "");
  } else {
    lines.push(...serveSection(rendering), "");
    if (rendering.clients) {
      lines.push(
        "## Verify", "", fence(rendering.clients.verify_command), "",
        "## Benchmark", "", fence(rendering.clients.benchmark_command), "",
        rendering.pd_launch ? "Run these clients on the proxy host (" + rendering.router.host + ") or bind its address in the interactive page for a remote client." : "These clients use the default target for this deployment. Host and port saved in the interactive page's Endpoints controls are local to that browser and are not carried by shared Markdown/JSON links.", "",
      );
    }
  }
  lines.push(...presetSection(recipe, rendering, strategies, origin));

  const notes = contextEntries(recipe, resolved, "notes", hardwareProfiles);
  if (notes.length) {
    lines.push("## Notes for this configuration", "");
    for (const n of notes) {
      if (n.title) lines.push(`### ${n.title}`, "");
      lines.push(pageLinks(n.body.trim(), recipe, origin), "");
    }
  }

  const matching = contextEntries(recipe, resolved, "troubleshooting", hardwareProfiles);
  if (matching.length) {
    lines.push("## Known issues", "");
    for (const t of matching) lines.push(`### ${t.title}`, "", pageLinks(t.body.trim(), recipe, origin), "");
  }

  if (recipe.guide?.trim()) {
    lines.push(
      "## Guide",
      "",
      "> Background reference. Commands in it are examples and may target another configuration — use the Serve section above.",
      "",
      pageLinks(demoteHeadings(recipe.guide.trim()), recipe, origin),
      "",
    );
  }
  return lines.join("\n");
}

export function recipeAgentPrompt({ hfId, summary, markdownUrl, pooled }) {
  const steps = pooled
    ? 'Fetch the recipe. Follow the steps under "Serve" in order, using the host or container specified for each step.'
    : 'Fetch it, check that the GPUs here match that configuration, then run the commands under "Install" and "Serve".';
  return [
    `Deploy ${hfId} with vLLM${pooled ? "" : " on this machine"}, following this recipe${summary ? ` (rendered for ${summary})` : ""}:`,
    markdownUrl,
    "",
    `${steps} If the hardware differs, change the URL's query string (the recipe lists the options under "Other configurations") and fetch it again.`,
  ].join("\n");
}

// The builder omits the guide from its initial payload. Fetch it only on copy,
// keeping site-specific inputs in the locally resolved commands.
export async function copySelectionMarkdown(recipe, resolved, options) {
  const response = await fetch(`/${recipe.hf_id}.json`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const { guide } = await response.json();
  return selectionMarkdown({ ...recipe, guide }, resolved, options);
}

// The `.md` / `.json` twin of a page URL: same path + extension, same query
// (selection params only). A bare `/<hf_id>.json` is the static whole-recipe
// file, so the JSON link always names the hardware to get the rendering.
export function selectionUrls(origin, hfId, query, hardware) {
  const q = new URLSearchParams();
  for (const k of SELECTION_PARAMS) if (query.get(k) != null) q.set(k, query.get(k));
  const qs = q.toString() ? `?${q}` : "";
  const jq = new URLSearchParams(q);
  if (!jq.has("hardware") && hardware) jq.set("hardware", hardware);
  return {
    page: `${origin}/${hfId}${qs}`,
    md: `${origin}/${hfId}.md${qs}`,
    json: `${origin}/${hfId}.json${jq.toString() ? `?${jq}` : ""}`,
  };
}
