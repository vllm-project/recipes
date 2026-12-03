"use client";

import { useState } from "react";
import { poolInstanceDescription, poolStages } from "@/lib/pool-stage-view";
import ShellCode from "./ShellCode";

export function PoolBindings({ plan, preset, image, values, onChange }) {
  return <div className="mt-3 min-w-0 space-y-2 text-sm">
    <p>{preset.label} · {plan.hosts.length} physical {plan.hosts.length === 1 ? "host" : "hosts"}</p>
    <p className="text-xs text-muted-foreground">Use the prepared model containers with the runtime and library paths initialized.
      {preset.source?.href && <> <a className="text-vllm-blue underline" href={preset.source.href}>Model tutorial</a></>}</p>
    {image && <p className="break-all text-xs">Image <code>{image}</code></p>}
    {plan.hosts.map((host) => <details key={host} className="rounded-lg border border-border">
      <summary className="cursor-pointer px-3 py-2 text-xs font-medium">Bindings for {host}</summary>
      <div className="grid gap-3 px-3 pb-3 sm:grid-cols-2">
        {plan.inputs?.filter((f) => f.host === host).map((f) => <label key={f.key} className="grid min-w-0 gap-1 text-xs">
          {f.label || f.variable}<input type="text" autoComplete="off" spellCheck={false}
            className="min-w-0 rounded-md border border-border bg-background px-2 py-1.5 font-mono"
            placeholder={"$" + f.variable} value={values[f.key] || ""} onChange={(e) => onChange(f.key, e.target.value)}/>
        </label>)}
      </div>
    </details>)}
    <p className="text-xs text-muted-foreground">Bindings apply to local copies. Shared links keep the shell variables.</p>
  </div>;
}

const select = "min-w-0 max-w-full rounded border border-[var(--command-fg)]/30 bg-[var(--command-bg)] px-2 py-1 text-xs text-[var(--command-fg)]";

export function PoolCommands({ result, CopyButton, verifyCmd, benchCmd, onCopy, onRankChange }) {
  const plan = result.pdLaunch;
  const stages = poolStages(plan, result.prefill, result.decode, result.router);
  const [view, setView] = useState(plan.preflight.length ? "preflight" : "stage-0");
  const [target, setTarget] = useState("");
  const role = ["prefill", "decode"].includes(view) ? result[view] : null;
  const selectedNode = role?.node_commands[role.currentNode];
  const stage = view.startsWith("stage-") ? stages[Number(view.slice(6))] : null;
  const commands = stage?.processes ?? (view === "preflight" ? plan.preflight.map((check) => ({ ...check, id: check.host })) :
    selectedNode ? [{ ...selectedNode, id: "node", label: "All processes on " + selectedNode.host }, ...selectedNode.instances] : []);
  const chosen = commands.find((c) => c.id === target) || commands[0];
  const command = view === "verify" ? verifyCmd : view === "benchmark" ? benchCmd : chosen?.command;
  return <div className="min-w-0 space-y-3 p-4 text-[var(--command-fg)]">
    <div className="flex flex-wrap items-baseline justify-between gap-2"><h3 className="text-sm font-semibold">Pool launch in existing containers</h3>
      {command && <CopyButton text={command} onCopy={onCopy}/>}</div>
    <div className="flex flex-wrap items-end gap-3 text-xs">
      <label className="grid min-w-0 gap-1">Launch sequence<select className={select} value={view} onChange={(e) => { setView(e.target.value); setTarget(""); }}>
        {plan.preflight.length > 0 && <option value="preflight">Read-only preflight on every host</option>}
        {stages.map((s, i) => <option key={i} value={"stage-" + i}>{s.number}. {s.processes.map((p) => p.id).join(", ") || "Readiness check"}</option>)}
        <option value="prefill">Prefill by node</option><option value="decode">Decode by node</option>
        {verifyCmd && <option value="verify">Verify through proxy</option>}{benchCmd && <option value="benchmark">Benchmark through proxy</option>}
      </select></label>
      {role && <label className="grid gap-1">Host<select className={select} value={role.currentNode} onChange={(e) => { onRankChange(view, Number(e.target.value)); setTarget(""); }}>
        {role.node_commands.map((n) => <option key={n.host} value={n.node_rank}>{n.host}</option>)}</select></label>}
      {commands.length > 1 && <label className="grid gap-1">{view === "preflight" ? "Host" : "Process"}<select className={select} value={chosen.id} onChange={(e) => setTarget(e.target.value)}>
        {commands.map((p) => <option key={p.id} value={p.id}>{p.label || p.id}</option>)}</select></label>}
    </div>
    {chosen && <p className="text-xs">Host <strong>{chosen.host}</strong>
      {chosen.devices && <> · {chosen.id} · {poolInstanceDescription(chosen)}</>}</p>}
    {stage?.readiness && <p className="text-xs">{stage.readiness}</p>}
    {role && <p className="text-xs">TP {role.tp} · PP {role.pp} · DP {role.dpSize}{role.pcp > 1 && <> · PCP {role.pcp}</>}{role.dcp > 1 && <> · DCP {role.dcp}</>} · {role.poolGpus} NPUs</p>}
    {["verify", "benchmark"].includes(view) && <p className="text-xs">Client target · proxy on {result.router.host}:{result.router.port}</p>}
    {command && <pre className="max-h-[36rem] overflow-auto text-xs"><ShellCode>{command}</ShellCode></pre>}
  </div>;
}
