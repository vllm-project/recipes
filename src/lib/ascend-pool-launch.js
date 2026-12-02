// Explicit host and rank assignments for Ascend PD presets. These are model
// processes inside existing containers, not vLLM multi-node TP workers.
const roles = ["prefill", "decode"];
const backends = { ascend_store_mooncake: "mooncake", ascend_store_memcache: "memcache" };
const validName = /^[a-z][a-z0-9_]*$/;
const envName = /^[A-Za-z_][A-Za-z0-9_]*$/;
const positive = (x) => Number.isSafeInteger(x) && x > 0;
const tcpPort = (x) => (positive(x) || (typeof x === "string" && /^[0-9]+$/.test(x))) && Number(x) > 0 && Number(x) <= 65535;
const unique = (values) => [...new Set(values)];
const fail = (message) => { throw new RangeError(`pd_launch: ${message}`); };

export const poolHostVariable = (host) => "HOST_" + host.toUpperCase();
export const isAscendPoolOption = (key) => Object.hasOwn(backends, key);

function reserve(used, key, where) {
  if (used.has(key)) fail(`${where} conflicts with ${used.get(key)} (${key})`);
  used.set(key, where);
}

function rpcPort(args) {
  let port;
  for (const [index, token] of args.entries()) {
    const match = /^(?:--data[-_]parallel[-_]rpc[-_]port|-dpp)(?:=(.*))?$/.exec(token);
    if (match) port = match[1] ?? args[index + 1] ?? "";
  }
  return port;
}

function reserveRpcPort(ports, role, instances, args) {
  const value = rpcPort(args);
  if (value == null) return;
  if (!tcpPort(value)) fail(role + ".--data-parallel-rpc-port is invalid");
  // Every rank connects to the one listener on the DP coordinator.
  const head = instances.find((inst) => inst.dp_start === 0);
  reserve(ports, head.host + ":" + Number(value), role + ".--data-parallel-rpc-port");
}

export function validateAscendPoolLaunch(preset, hardware) {
  const layout = preset.pd_launch;
  if (!layout) return;
  const selection = preset.select || {};
  if (!isAscendPoolOption(selection.kv_offload) || selection.pd_router !== "ascend"
      || selection.pd_connector !== "mooncake_ascend" || preset.strategy !== "pd_cluster"
      || hardware?.brand !== "Huawei") fail("requires an Ascend Store backend and Ascend PD router/connector on Huawei hardware");
  if ((selection.frontend && selection.frontend !== "python") || (selection.dcp ?? 1) !== 1)
    fail("requires the Python frontend and DCP1");
  const { hosts, proxy, stages } = layout;
  if (!Array.isArray(hosts) || !hosts.length || hosts.some((h) => typeof h !== "string" || !validName.test(h)) || unique(hosts).length !== hosts.length)
    fail("hosts must be unique physical host IDs");
  if (!hosts.includes(proxy?.host) || !tcpPort(preset.router_port)) fail("proxy host or router_port is invalid");
  if (layout.model_path != null && (typeof layout.model_path !== "string"
      || !/^(?:\/|\${[A-Za-z_][A-Za-z0-9_]*}(?:\/|$))/.test(layout.model_path)))
    fail("model_path must be absolute or start with a container variable");
  const unset = layout.unset_env || [];
  if (!Array.isArray(unset) || unset.some((name) => typeof name !== "string" || !envName.test(name)) || unique(unset).length !== unset.length)
    fail("unset_env must contain unique environment names");
  const essential = new Set(["PYTHONHASHSEED", "ASCEND_RT_VISIBLE_DEVICES", "HCCL_IF_IP", "VLLM_HOST_IP",
    selection.kv_offload === "ascend_store_mooncake" ? "MOONCAKE_CONFIG_PATH" : "MMC_LOCAL_CONFIG_PATH",
    ...hosts.map(poolHostVariable)]);
  const layers = [preset, ...roles.map((role) => preset.roles?.[role])];
  for (const value of [layout.model_path, ...layers.flatMap((layer) => [...(layer?.args || []), ...Object.values(layer?.env || {})])]) {
    for (const match of String(value).matchAll(reference)) essential.add(match[1] || match[2]);
  }
  for (const name of unset) if (essential.has(name)) fail("unset_env conflicts with required variable " + name);
  const proxyFlags = new Set();
  const proxyArgs = proxy.args || [];
  if (!Array.isArray(proxyArgs)) fail("proxy.args must be a list");
  for (let i = 0; i < proxyArgs.length; i += 2) {
    const [flag, value] = proxyArgs.slice(i, i + 2);
    if (!["--workers", "--max-retries"].includes(flag) || proxyFlags.has(flag) || !/^\d+$/.test(value)
        || !Number.isSafeInteger(Number(value)) || (flag === "--workers" && Number(value) < 1)) fail("invalid proxy args: " + flag);
    proxyFlags.add(flag);
  }
  const ids = new Set(["proxy"]);
  const usedHosts = new Set([proxy.host]);
  const devices = new Map(), ports = new Map(), ipc = new Map();
  reserve(ports, proxy.host + ":" + preset.router_port, "proxy");
  for (const role of roles) {
    const cfg = preset.roles?.[role];
    if (!cfg || !positive(cfg.tp) || !positive(cfg.pp ?? 1) || (cfg.pcp ?? 1) !== 1 || !cfg.instances?.length)
      fail(role + " requires tp, PCP1, and at least one instance");
    if (!["tp", "tep", "dep"].includes(cfg.parallelism)) fail(role + " requires an explicit parallelism");
    if (cfg.rank_arg && !["rank", "start_rank"].includes(cfg.rank_arg)) fail(role + ".rank_arg is invalid");
    if (!cfg.rank_arg && cfg.instances.length > 1) fail(role + " needs rank_arg for multiple instances");
    const ranks = new Map();
    for (const inst of cfg.instances) {
      const where = role + "." + inst.id;
      if (typeof inst.id !== "string" || !validName.test(inst.id) || ids.has(inst.id)) fail(where + ": duplicate or invalid ID");
      ids.add(inst.id);
      if (!hosts.includes(inst.host)) fail(where + ": unknown host");
      usedHosts.add(inst.host);
      if (!Number.isSafeInteger(inst.dp_start) || inst.dp_start < 0 || !positive(inst.local_dp)
          || (cfg.rank_arg === "rank" && inst.local_dp !== 1)) fail(where + ": invalid DP range");
      if (!Array.isArray(inst.devices) || inst.devices.length !== cfg.tp * (cfg.pp ?? 1) * inst.local_dp)
        fail(where + ": devices must match TP × PP × local_dp");
      for (const device of inst.devices) {
        if (!Number.isInteger(device) || device < 0 || device >= hardware.gpu_count) fail(where + ": device out of range");
        reserve(devices, inst.host + ":" + device, where);
      }
      if (!positive(inst.http_port) || !tcpPort(inst.http_port) || !tcpPort(inst.kv_port)) fail(where + ": invalid HTTP or KV port");
      reserve(ports, inst.host + ":" + inst.http_port, where + ".http_port");
      reserve(ports, inst.host + ":" + Number(inst.kv_port), where + ".kv_port");
      if (!((Number.isSafeInteger(inst.lookup_id) && inst.lookup_id >= 0)
            || (typeof inst.lookup_id === "string" && /^[A-Za-z0-9_.-]+$/.test(inst.lookup_id)))) fail(where + ": invalid lookup_id");
      const rpcDir = cfg.env?.VLLM_RPC_BASE_PATH ?? preset.env?.VLLM_RPC_BASE_PATH ?? "";
      for (let rank = inst.dp_start; rank < inst.dp_start + inst.local_dp; rank++) {
        reserve(ranks, rank, where);
        reserve(ipc, [inst.host, rpcDir, String(inst.lookup_id), rank].join(":"), where + ".lookup_id");
      }
    }
    if (Math.max(...ranks.keys()) !== ranks.size - 1) fail(role + ": DP rank ranges must cover 0..DP-1");
    if (cfg.nodes != null && cfg.nodes !== unique(cfg.instances.map((i) => i.host)).length) fail(role + ".nodes conflicts with the physical layout");
    reserveRpcPort(ports, role, cfg.instances, [...(preset.args || []), ...(cfg.args || [])]);
  }
  if (usedHosts.size !== hosts.length) fail("every declared host must be used");
  const started = new Set();
  if (!Array.isArray(stages) || !stages.length) fail("stages are required");
  for (const stage of stages) {
    if (stage.start != null && !Array.isArray(stage.start)) fail("stage.start must be an array of IDs");
    if (!stage.start?.length && !stage.wait) fail("each stage needs start or wait");
    for (const id of stage.start || []) {
      if (!ids.has(id) || started.has(id)) fail("unknown or repeated stage target: " + id);
      started.add(id);
    }
    const wait = stage.wait;
    if (wait == null || (wait === "http_ready" && stage.start?.length)) continue;
    if (Array.isArray(wait.http_ready) && wait.http_ready.length && wait.http_ready.every((id) => started.has(id) && id !== "proxy")) continue;
    if (started.has(wait.instance) && typeof wait.log_contains === "string" && wait.log_contains.trim()) continue;
    fail("invalid readiness condition or reference to a process that has not started");
  }
  const lastStart = stages.filter((s) => s.start?.length).at(-1)?.start;
  if (started.size !== ids.size || lastStart?.length !== 1 || lastStart[0] !== "proxy")
    fail("stages must start all instances once and finish with the proxy");
}

export function poolRoleMeta(preset, role, rank = 0) {
  const cfg = preset.roles[role];
  const hosts = unique(cfg.instances.map((i) => i.host));
  const currentNode = Math.max(0, Math.min(hosts.length - 1, Number.isInteger(rank) ? rank : 0));
  const local = cfg.instances.filter((i) => i.host === hosts[currentNode]);
  return { nodes: hosts.length, parallelism: cfg.parallelism, tp: cfg.tp, pp: cfg.pp ?? 1, pcp: 1,
    dpSize: cfg.instances.reduce((n, i) => n + i.local_dp, 0), dpLocal: local.reduce((n, i) => n + i.local_dp, 0),
    poolGpus: cfg.instances.reduce((n, i) => n + i.devices.length, 0), currentNode,
    startRank: Math.min(...local.map((i) => i.dp_start)), internalDp: !cfg.rank_arg };
}

export function poolInstanceFlags(preset, role, instance) {
  const cfg = preset.roles[role], meta = poolRoleMeta(preset, role);
  const flags = ["--port", String(instance.http_port), "--tensor-parallel-size", String(meta.tp),
    "--pipeline-parallel-size", String(meta.pp)];
  if (meta.dpSize > 1) flags.push("--data-parallel-size", String(meta.dpSize));
  if (cfg.rank_arg) flags.push("--data-parallel-size-local", String(instance.local_dp));
  if (cfg.rank_arg) flags.push(cfg.rank_arg === "rank" ? "--data-parallel-rank" : "--data-parallel-start-rank", String(instance.dp_start));
  if (cfg.parallelism !== "tp") flags.push("--enable-expert-parallel");
  return flags;
}

// The argv is safe to pass to execve directly. Only references in author-owned
// templates expand in the shell; operator input is always one literal argument.
const reference = /\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)/g;
function quote(value) {
  const s = String(value);
  return /^[A-Za-z0-9_./=:@,+%-]+$/.test(s) ? s : "'" + s.replaceAll("'", "'\\''") + "'";
}
function template(value, bindings, shell = false) {
  const text = String(value), pieces = [];
  let cursor = 0;
  const literal = (s) => shell ? quote(s) : s;
  for (const match of text.matchAll(reference)) {
    if (match.index > cursor) pieces.push(literal(text.slice(cursor, match.index)));
    const name = match[1] || match[2];
    pieces.push(Object.hasOwn(bindings, name) ? literal(bindings[name]) : shell ? '"${' + name + '}"' : match[0]);
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length || !pieces.length) pieces.push(literal(text.slice(cursor)));
  return pieces.join("");
}
function shellCommand(argv) { return argv.map(quote).join(" "); }

const guard = `import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\\s*" + re.escape(key) + r"(?=[\\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\\s*" + re.escape(key) + r"\\s*=\\s*false\\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
`;
const supervisor = `import os, signal, subprocess, sys, time
workers = []
stopping = None
def stop(signum, frame):
    global stopping
    stopping = signum
def notify(sig):
    for worker in workers:
        try:
            os.killpg(worker.pid, sig)
        except ProcessLookupError:
            pass
for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, stop)
try:
    for script in sys.argv[1:]:
        if stopping is not None:
            raise SystemExit(128 + stopping)
        workers.append(subprocess.Popen(["bash", "-c", script], start_new_session=True))
    while True:
        if stopping is not None:
            raise SystemExit(128 + stopping)
        statuses = [worker.poll() for worker in workers]
        for status in statuses:
            if status not in (0, None):
                raise SystemExit(status if status > 0 else 128 - status)
        if all(status == 0 for status in statuses):
            break
        time.sleep(0.1)
finally:
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    notify(stopping or signal.SIGTERM)
    deadline = time.monotonic() + 2
    for worker in workers:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    notify(signal.SIGKILL)
    for worker in workers:
        worker.wait()`;

function makeCheck(paths, bindings) {
  return "python3 - " + unique(paths).map((p) => template(p, bindings, true)).join(" ") + " <<'PY'\n" + guard + "PY";
}

function instanceEnv(preset, role, inst, env, unset) {
  const local = "$" + poolHostVariable(inst.host);
  const perRoleHosts = unique(preset.roles[role].instances.map((i) => i.host));
  const values = { ...env };
  for (const key of unset) {
    // A role may set a clean hardware-specific value after the shared unset.
    const explicit = preset.roles[role].env?.[key] ?? preset.env?.[key];
    if (explicit == null) delete values[key];
    else values[key] = explicit;
  }
  for (const key of ["HCCL_IF_IP", "VLLM_HOST_IP"]) {
    if (values[key] == null || /^\$\{?(?:(?:PREFILL|DECODE)_NODE_\d+|HOST_IP)\}?$/.test(values[key]))
      values[key] = local;
  }
  for (const key of Object.keys(values)) {
    if (!envName.test(key)) fail("invalid environment key " + key);
    if (values[key] === "$HOST_IP" || values[key] === "${HOST_IP}") values[key] = local;
    if (["HCCL_IF_IP", "VLLM_HOST_IP"].includes(key) && values[key] === "$" + poolHostVariable(perRoleHosts[0])) values[key] = local;
  }
  const devices = inst.devices.join(",");
  if (values.ASCEND_RT_VISIBLE_DEVICES != null && String(values.ASCEND_RT_VISIBLE_DEVICES) !== devices)
    fail(role + "." + inst.id + ": ASCEND_RT_VISIBLE_DEVICES conflicts with its instance layout");
  values.ASCEND_RT_VISIBLE_DEVICES = devices;
  return values;
}

function poolConnector(preset, role, inst, transfer) {
  const backend = backends[preset.select.kv_offload], kvRole = role === "prefill" ? "kv_producer" : "kv_consumer";
  if (!["MooncakeConnectorV1", "MooncakeConnectorV2"].includes(transfer?.kv_connector))
    fail(role + "." + inst.id + ": --kv-transfer-config must name the live Mooncake transfer connector");
  if (transfer.kv_role !== kvRole) fail(role + "." + inst.id + ": conflicting transfer kv_role");
  const extra = { ...transfer.kv_connector_extra_config };
  if (transfer.kv_port != null && transfer.kv_port !== inst.kv_port)
    fail(role + "." + inst.id + ": transfer kv_port conflicts with its instance layout");
  for (const lane of roles) {
    const meta = poolRoleMeta(preset, lane);
    const topology = { dp_size: meta.dpSize, tp_size: meta.tp };
    if (meta.pp !== 1 || extra[lane]?.pp_size != null) topology.pp_size = meta.pp;
    for (const [key, expected] of Object.entries(topology)) {
      const value = extra[lane]?.[key];
      if (value != null && value !== expected) fail(role + "." + inst.id + ": conflicting transfer " + lane + "." + key);
    }
    extra[lane] = { ...extra[lane], ...topology };
  }
  return { kv_connector: "MultiConnector", kv_role: kvRole, kv_connector_extra_config: { connectors: [
    { ...transfer, kv_role: kvRole, kv_port: inst.kv_port, kv_connector_extra_config: extra },
    { kv_connector: "AscendStoreConnector", kv_role: kvRole, kv_connector_extra_config: {
      backend, lookup_rpc_port: inst.lookup_id, ...(backend === "memcache" && { use_layerwise: false }),
    } },
  ] } };
}

const ownedArgs = new Set(["--port", "--tensor-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size",
  "--decode-context-parallel-size", "--dcp-comm-backend",
  "--data-parallel-size", "--data-parallel-size-local", "--data-parallel-rank", "--data-parallel-start-rank",
  "--data-parallel-multi-port-external-lb", "--data-parallel-external-lb", "--data-parallel-hybrid-lb",
  "--headless", "--nnodes", "--node-rank"]);
export function verifyPoolInstanceFlags(preset, role, inst, flags) {
  const required = poolInstanceFlags(preset, role, inst);
  const expected = new Map([["--prefill-context-parallel-size", "1"], ["--decode-context-parallel-size", "1"],
    ["--data-parallel-size", "1"], ["--data-parallel-size-local", String(inst.local_dp)]]);
  for (let i = 0; i < required.length; i += 2) {
    if (ownedArgs.has(required[i])) expected.set(required[i], required[i+1]);
  }
  for (const key of ownedArgs) {
    if (flags.has(key) && (!expected.has(key) || String(flags.get(key)) !== expected.get(key)))
      fail(role + "." + inst.id + ": " + key + " conflicts with its instance layout");
  }
  for (const key of required.filter((flag) => ownedArgs.has(flag))) if (!flags.has(key)) fail(role + "." + inst.id + ": missing " + key);
}

export function renderAscendPoolLaunch({ preset, pdNodes, poolInputs = {}, build, proxy, selectedConnector }) {
  const layout = preset.pd_launch, backend = backends[preset.select.kv_offload];
  const unset = unique([...(backend === "mooncake" ? ["MOONCAKE_MASTER", "MOONCAKE_GLOBAL_SEGMENT_SIZE"] : []), ...(layout.unset_env || [])]);
  const bindings = {}, addresses = {}, inputs = [];
  for (const host of layout.hosts) {
    const variable = poolHostVariable(host);
    const key = "hosts." + host + ".address";
    const value = poolInputs[key] || poolInputs[variable];
    if (value) bindings[variable] = value;
    addresses[host] = "$" + variable;
    inputs.push({ key, host, variable, label: host + " address" });
  }
  const normalize = (text, host) => String(text)
    .replace(/\$\{?(PREFILL|DECODE)_NODE_(\d+)\}?/g, (full, role, n) => {
      const target = unique(preset.roles[role.toLowerCase()].instances.map((i) => i.host))[Number(n) - 1];
      if (!target) fail("unknown role host variable " + full);
      return addresses[target];
    }).replace(/\$\{HOST_IP\}|\$HOST_IP\b/g, addresses[host]);
  for (const [key, value] of Object.entries(poolInputs)) {
    if (/^[A-Z_][A-Z0-9_]*$/.test(key) && value !== "" && value != null) bindings[key] = String(value);
  }
  const hostBindings = new Map(layout.hosts.map((host) => [host, { ...bindings }]));
  const siteFields = new Set(inputs.map((field) => field.key));
  const hostVariables = new Set(layout.hosts.map(poolHostVariable));
  function collectSiteFields(host, values) {
    for (const value of values) for (const match of String(value).matchAll(reference)) {
      const variable = match[1] || match[2];
      const key = "hosts." + host + "." + variable;
      if (hostVariables.has(variable) || siteFields.has(key)) continue;
      siteFields.add(key);
      inputs.push({ key, host, variable, label: variable });
      if (poolInputs[key]) hostBindings.get(host)[variable] = String(poolInputs[key]);
    }
  }
  const workers = [], paths = new Map(layout.hosts.map((h) => [h, []]));
  const ports = new Map([[layout.proxy.host + ":" + preset.router_port, "proxy"]]);
  for (const role of roles) for (const inst of preset.roles[role].instances) {
    const base = build(role, inst);
    const serve = [...base.argv];
    if (layout.model_path != null) serve[2] = layout.model_path;
    const at = serve.lastIndexOf("--kv-transfer-config");
    if (at < 0) fail(role + "." + inst.id + ": missing transfer connector");
    serve[at + 1] = JSON.stringify(poolConnector(preset, role, inst, JSON.parse(serve[at + 1])));
    const argv = serve.map((token) => normalize(token, inst.host));
    const env = Object.fromEntries(Object.entries(instanceEnv(preset, role, inst, base.env, unset)).map(([k, v]) => [k, normalize(v, inst.host)]));
    collectSiteFields(inst.host, [...Object.values(env), ...argv]);
    const key = backend === "memcache" ? "MMC_LOCAL_CONFIG_PATH" : "MOONCAKE_CONFIG_PATH";
    if (!env[key]) fail(role + "." + inst.id + ": missing " + key);
    paths.get(inst.host).push(env[key]);
    reserve(ports, inst.host + ":" + Number(inst.http_port), inst.id + ".http_port");
    reserve(ports, inst.host + ":" + Number(inst.kv_port), inst.id + ".kv_port");
    workers.push({ ...inst, role, argv, env });
  }
  for (const role of roles) {
    const lane = workers.filter((worker) => worker.role === role);
    reserveRpcPort(ports, role, lane, lane[0].argv);
  }
  const preflight = [];
  if (backend === "memcache") for (const [host, entries] of paths) {
    if (!entries.length) continue;
    const files = unique(entries);
    const vars = hostBindings.get(host);
    const script = "set -eu\n" + makeCheck(files, vars);
    preflight.push({ host, paths: files.map((p) => template(p, vars)), command: script, argv: ["bash","-c",script] });
  }
  const result = {};
  for (const role of roles) {
    const cfg = preset.roles[role];
    const hosts = unique(cfg.instances.map((i) => i.host));
    const node_commands = hosts.map((host, node_rank) => {
      const vars = hostBindings.get(host);
      const instances = workers.filter((w) => w.host === host && w.role === role).map((worker) => {
        const env = {}, lines = ["set -eu"];
        if (unset.length) lines.push("unset " + unset.join(" "));
        for (const [key, value] of Object.entries(worker.env)) {
          env[key] = template(value, vars);
          lines.push("export " + key + "=" + template(value, vars, true));
        }
        if (backend === "memcache") lines.push(makeCheck(paths.get(host), vars));
        else lines.push('test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }');
        lines.push("exec " + worker.argv.map((x) => template(x, vars, true)).join(" "));
        const command = lines.join("\n");
        return { ...worker, env, serve_argv: worker.argv.map((x) => template(x, vars)), command, argv: ["bash","-c",command] };
      });
      if (instances.length === 1) {
        const { command, argv, env } = instances[0];
        return { node_rank, host, instances, command, argv, env };
      }
      const argv = ["python3", "-c", supervisor, ...instances.map((i) => i.command)];
      return { node_rank, host, instances, argv, command: shellCommand(argv), env: {} };
    });
    const meta = poolRoleMeta(preset, role, pdNodes?.[role]?.rank);
    result[role] = { ...meta, ...node_commands[meta.currentNode], node_commands };
  }
  const endpointArgs = roles.flatMap((role) => {
    const label = role === "prefill" ? "prefiller" : "decoder";
    const instances = preset.roles[role].instances;
    return ["--" + label + "-hosts", ...instances.map((i) => addresses[i.host]),
      "--" + label + "-ports", ...instances.map((i) => String(i.http_port))];
  });
  const proxyArgv = ["python", proxy.script, "--host", "0.0.0.0", "--port", String(preset.router_port), ...endpointArgs, ...(layout.proxy.args || [])];
  return { deployType: "pd_cluster", nodeCount: layout.hosts.length, pdRouter: "ascend", orchestrator: "ascend-proxy",
    frontendRequired: "python", kvConnector: { selected: selectedConnector, install: [], unavailableReason: null },
    pdLaunch: { ...layout, backend: preset.select.kv_offload, preflight, inputs },
    router: { host: layout.proxy.host, label: proxy.display_name, port: preset.router_port,
      argv: proxyArgv.map((x) => template(x, bindings)), command: proxyArgv.map((x) => template(x, bindings, true)).join(" ") }, ...result };
}
