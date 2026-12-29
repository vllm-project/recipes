import { layerwisePush, poolConnector, reservePoolConnector } from "./ascend-pool-connectors.js";
import { ascendDeviceNodes, ascendDockerFlags, ascendHostMounts, ascendMountTable } from "./ascend-docker.js";
import { isEnvPassthrough } from "./env-format.js";
import { applyEnvLayer } from "./recipe-env.js";
import { createMemcacheConfig, memoryConfigCheck, newDramCheck, checkMemcacheEndpoints } from "./ascend-memcache-config.js";
import { supportsDcpSize } from "./instance-topology.js";
import { ascendPdRouters, buildMotorRouter, coordinatorPorts, isIPv4, validateCoordinator } from "./motor-router.js";
// A process starts one command in a prepared container. Multiple commands
// can participate in one model-parallel group or serve separate DP ranks.
const roles = ["prefill", "decode"];
const backends = { ascend_store_mooncake: "mooncake", ascend_store_memcache: "memcache" };
const validName = /^[a-z][a-z0-9_]*$/;
const envName = /^[A-Za-z_][A-Za-z0-9_]*$/;
const positive = (x) => Number.isSafeInteger(x) && x > 0;
const tcpPort = (x) => (positive(x) || (typeof x === "string" && /^[0-9]+$/.test(x))) && Number(x) > 0 && Number(x) <= 65535;
const unique = (values) => [...new Set(values)];
const fail = (message) => { throw new RangeError(`pd_launch: ${message}`); };
const isText = (value) => typeof value === "string" && value.trim().length > 0;

export const poolHostVariable = (host) => "HOST_" + host.toUpperCase();
export const isAscendPoolOption = (key) => Object.hasOwn(backends, key);
export const poolHttpPorts = (worker) => worker.headless ? [] : worker.http_ports ?? [worker.http_port];

const singleEngineStrategies = ["single_node_tp", "single_node_tep", "single_node_dep"];
export function validateSingleEnginePool(preset, hardware) {
  const pool = preset.single_engine_pool;
  const backend = backends[preset.select?.kv_offload];
  if (hardware?.brand !== "Huawei" || !isAscendPoolOption(preset.select?.kv_offload) || !singleEngineStrategies.includes(preset.strategy)
      || preset.pd_launch || preset.roles || preset.select?.pd_connector || preset.select?.pd_router) {
    throw new RangeError("single_engine_pool requires a Huawei single-engine TP, TEP or DEP preset and an Ascend Store backend");
  }
  if (preset.default || !preset.variants?.length)
    throw new RangeError("single_engine_pool must be opt-in and name the qualified variants");
  if (preset.select?.frontend && preset.select.frontend !== "python")
    throw new RangeError("single_engine_pool requires the Python frontend");
  if (pool.memcache_storage !== undefined && (backend !== "memcache" || !["dram", "ssd"].includes(pool.memcache_storage)))
    throw new RangeError("single_engine_pool.memcache_storage must be dram or ssd on a Memcache preset");
  if (pool.extra_config && (Object.hasOwn(pool.extra_config, "backend")
      || (pool.extra_config.use_layerwise !== undefined && typeof pool.extra_config.use_layerwise !== "boolean")))
    throw new RangeError("single_engine_pool.extra_config cannot override the selected backend; use_layerwise must be boolean");
}

function groupMembers(processes, worker) {
  return worker.group == null ? [worker] : processes.filter((other) => other.group === worker.group);
}

function roleDcp(preset, role) {
  return preset.roles[role].dcp ?? (role === "decode" ? preset.select.dcp : null) ?? 1;
}

function validBind(bind, hosts, ipv4Only = false) {
  if (typeof bind !== "string" || !bind) return false;
  if (hosts.some((host) => bind === "$" + poolHostVariable(host) || bind === "${" + poolHostVariable(host) + "}")) return true;
  if (/^[.\d]+$/.test(bind)) return isIPv4(bind);
  if (ipv4Only) return false;
  // URL's hostname parser validates IPv6, including compressed forms.
  if (bind.includes(":")) {
    if (!/^[a-fA-F0-9:.]+$/.test(bind)) return false;
    try { return Boolean(new URL("http://[" + bind + "]").hostname); } catch { return false; }
  }
  return bind.length <= 253 && bind.split(".").every((v) => /^[a-z\d](?:[a-z\d-]{0,61}[a-z\d])?$/i.test(v));
}

// Decode calls the layerwise proxy back on its advertised listening address.
function checkProxyMode(layout, bind, protocols) {
  const mode = layout.proxy.mode ?? "standard";
  if (mode === "standard") return;
  if (mode !== "layerwise" || (protocols && !protocols.has(layerwisePush)))
    fail("proxy.mode layerwise requires MooncakeConnectorV2 live layerwise push");
  if (layout.proxy.args?.includes("--workers")) fail("the layerwise proxy does not accept --workers");
  checkLayerwiseBind(layout, bind);
}

function checkLayerwiseBind(layout, bind) {
  if (!validBind(bind, layout.hosts)) fail("the layerwise proxy requires a reachable proxy.bind address");
  const address = bind.includes(":") ? new URL("http://[" + bind + "]").hostname : bind.toLowerCase();
  if (address === "0.0.0.0" || address === "[::]" || (layout.hosts.length > 1 &&
      (address === "localhost" || address === "[::1]" || address.startsWith("127."))))
    fail("the layerwise proxy requires a proxy.bind address reachable by Decode");
}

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

function cliValue(args, flag, alias) {
  let value;
  for (const [i, token] of args.entries()) {
    const [name] = token.split("=", 1);
    if (name.replaceAll("_", "-") === flag || name === alias)
      value = token.length > name.length ? token.slice(name.length + 1) : args[i + 1];
  }
  return value;
}

function normalizeHostRefs(value, host, preset) {
  return String(value).replace(/\$\{(PREFILL|DECODE)_NODE_(\d+)\}|\$(PREFILL|DECODE)_NODE_(\d+)\b/g,
    (full, bracedRole, bracedRank, role, rank) => {
      const lane = preset.roles[(bracedRole || role).toLowerCase()];
      const target = unique(lane.processes.map((i) => i.host))[Number(bracedRank || rank) - 1];
      if (!target) fail("unknown role host variable " + full);
      return bracedRole ? "${" + poolHostVariable(target) + "}" : "$" + poolHostVariable(target);
    }).replace(/\$\{HOST_IP\}|\$HOST_IP\b/g, (ref) =>
      ref === "$HOST_IP" ? "$" + poolHostVariable(host) : "${" + poolHostVariable(host) + "}");
}

// Check the authored layout and the merged worker commands against the role's
// model-parallel master or shared DP coordinator, including headless peers.
function checkRendezvous(preset, role, processes, argvFor, bind) {
  const expected = new Map();
  const dpHead = processes.find((worker) => worker.dp_start === 0 && (!worker.group || worker.node_rank === 0));
  function check(worker, slot, address, port) {
    const host = normalizeHostRefs(address, worker.host, preset);
    const resolved = bind ? bind(host, worker.host) : host;
    const canonical = resolved.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (_, name) => "$" + name);
    const key = canonical + ":" + Number(port);
    // When editing the site inputs, peers may still contain placeholders.
    // Compare like values until the remaining shared address has been filled.
    const phase = bind && canonical.includes("$") ? "template " + slot : slot;
    if (expected.has(phase) && expected.get(phase) !== key)
      fail(role + "." + worker.id + ": " + slot + " rendezvous address/port conflicts with its peers");
    expected.set(phase, key);
  }
  for (const worker of processes) {
    const argv = argvFor(worker);
    if (worker.group) {
      const leader = processes.find((peer) => peer.group === worker.group && peer.node_rank === 0);
      check(worker, "MP group " + worker.group, cliValue(argv, "--master-addr") ?? "$" + poolHostVariable(leader.host),
        cliValue(argv, "--master-port") ?? 29501);
    } else if (processes.length > 1) {
      check(worker, "DP", cliValue(argv, "--data-parallel-address", "-dpa") ?? "$" + poolHostVariable(dpHead.host), rpcPort(argv) ?? 29550);
    }
  }
}

function reserveControlPorts(ports, role, worker, meta, args) {
  function listener(port, label) {
    if (!tcpPort(port)) fail(label + ": invalid port");
    reserve(ports, worker.host + ":" + Number(port), label);
  }
  const rpc = rpcPort(args);
  if (rpc != null && !tcpPort(rpc)) fail(role + ".--data-parallel-rpc-port is invalid");
  if (worker.http_ports) listener(cliValue(args, "--data-parallel-supervisor-port") ?? 9256, worker.id + " DP supervisor");
  if (worker.group && worker.node_rank === 0)
    listener(cliValue(args, "--master-port") ?? 29501, worker.id + " MP master");
  // A multi-port supervisor starts one engine per child process. A single
  // frontend that owns the entire DP world instead uses a local IPC handshake.
  const localEngines = worker.http_ports ? 1 : worker.local_dp;
  if (worker.dp_start === 0 && (!worker.group || worker.node_rank === 0) && localEngines < meta.dpSize)
    listener(rpc ?? 29550, role + ".--data-parallel-rpc-port");
}

function checkListeners(ports, ipc, config, worker, meta, env) {
  reservePoolConnector(config, worker, meta, env,
    (port, label) => reserve(ports, worker.host + ":" + port, label),
    (parts, label) => reserve(ipc, JSON.stringify([worker.host, ...parts]), label));
}

function topologyOf(preset, architecture) {
  return Object.fromEntries(roles.map((role) => [role, { ...poolRoleMeta(preset, role), architecture }]));
}

// A file can serve a whole role or just one host in a distributed role.
function configHosts(preset, entry) {
  const hosts = entry.roles
    ? unique(entry.roles.flatMap((role) => (preset.roles?.[role]?.processes || []).map((worker) => worker.host)))
    : preset.pd_launch.hosts;
  if (entry.host == null) return hosts;
  if (!hosts.includes(entry.host)) fail("pool_config." + entry.id + " host does not serve its selected roles");
  return [entry.host];
}

function singleVariable(value) {
  const [name] = requiredVariables(value);
  return name && isEnvPassthrough(name, value.trim()) ? name : undefined;
}

function poolEnvExport(name, value, bindings) {
  if (isEnvPassthrough(name, value) && !Object.hasOwn(bindings, name)) {
    if (name === "MMC_LOCAL_CONFIG_PATH") return 'export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:?Set the LocalService config path}"';
    return "export " + name;
  }
  return "export " + name + "=" + template(value, bindings, true);
}

function validatePoolSteps(preset, backend) {
  const layout = preset.pd_launch, hosts = layout.hosts;
  const { container, pool_config = [], pool_service = [] } = layout;
  if (container != null) {
    if (typeof container !== "object" || Array.isArray(container)) fail("container must be an object");
    for (const key of ["host_prep", "reuse_host_prep", "note", "name"]) {
      if (container[key] != null && !isText(container[key])) fail("container." + key + " must be a nonempty string");
    }
    for (const key of ["volumes", "devices", "passthrough_env"]) {
      const list = container[key];
      if (list != null && (!Array.isArray(list) || list.some((value) => !isText(value)))) fail("container." + key + " must be an array of nonempty strings");
    }
    if ((container.passthrough_env || []).some((name) => !envName.test(name))) fail("container.passthrough_env must name environment variables");
    if (container.shm_size != null && !/^\d+[kmg]?b?$/i.test(container.shm_size)) fail("container.shm_size must be a Docker size such as 500g");
    if (container.ipc != null && container.ipc !== "host") fail("container.ipc must be host");
  }
  const seen = new Set();
  for (const [name, entries] of [["pool_config", pool_config], ["pool_service", pool_service]]) {
    if (!Array.isArray(entries)) fail(name + " must be an array");
    for (const entry of entries) {
      if (!entry || !/^[a-z][a-z0-9_-]*$/.test(entry.id || "")) fail(name + " entries need a lowercase id");
      if (seen.has(entry.id)) fail("duplicate pool step id: " + entry.id);
      seen.add(entry.id);
      if (entry.host != null && !hosts.includes(entry.host)) fail(name + "." + entry.id + " names an undeclared host");
      if (entry.roles != null && (!Array.isArray(entry.roles) || !entry.roles.length || entry.roles.some((role) => !roles.includes(role))))
        fail(name + "." + entry.id + " names an unknown role");
    }
  }
  for (const entry of pool_config) {
    configHosts(preset, entry);
    if (entry.memcache_template !== undefined) {
      if (backend !== "memcache" || !["mmc-local.conf", "mmc-meta.conf", false].includes(entry.memcache_template) || !isText(entry.text))
        fail("pool_config." + entry.id + " needs a Memcache template choice and INI text");
      if (!memcacheOverrides(entry).size) fail("pool_config." + entry.id + " needs INI settings");
    }
    if (!isText(entry.path) || ![...requiredVariables(entry.path)].length) fail("pool_config." + entry.id + " needs a path that names its environment variable");
    if ((entry.content != null) === (entry.text != null)) fail("pool_config." + entry.id + " needs exactly one of content or text");
    if (entry.text != null && !isText(entry.text)) fail("pool_config." + entry.id + " needs nonempty text");
  }
  for (const entry of pool_service) {
    if (!hosts.includes(entry.host)) fail("pool_service." + entry.id + " needs a declared host");
    if (!isText(entry.command)) fail("pool_service." + entry.id + " needs a command");
    if (entry.ready_when !== undefined && !isText(entry.ready_when)) fail("pool_service." + entry.id + " needs a nonempty ready_when");
    if (entry.memcache_config !== undefined || entry.memcache_storage !== undefined) {
      const config = pool_config.find((file) => file.id === entry.memcache_config);
      if (backend !== "memcache" || !["dram", "ssd"].includes(entry.memcache_storage) || !config ||
          config.memcache_template === "mmc-meta.conf" || !configHosts(preset, config).includes(entry.host))
        fail("pool_service." + entry.id + " needs memcache_storage and a LocalService memcache_config on its host");
    }
  }
}

function commentLines(note) {
  const text = String(note || "").trim();
  return text ? text.split("\n").map((line) => "# " + line) : [];
}

const diskPolicyKey = "ubsio.standalone.force_new_disk";

function memcacheOverrides(entry) {
  const overrides = new Map();
  for (const line of entry.text.split("\n")) {
    if (!line.trim() || /^[ \t]*[#;]/.test(line)) continue;
    const match = /^([\w.-]+)\s*=\s*(.*?)\s*$/.exec(line.trim());
    if (!match || overrides.has(match[1])) fail("pool_config." + entry.id + " needs unique INI key=value overrides");
    const [, key, value] = match;
    if (key.toLowerCase() === diskPolicyKey) {
      if (key !== diskPolicyKey) fail("pool_config." + entry.id + " must spell " + diskPolicyKey + " in lowercase");
      if (!["true", "false"].includes(value) && !singleVariable(value))
        fail("pool_config." + entry.id + " needs true, false or a site variable for " + diskPolicyKey);
    }
    overrides.set(key, value);
  }
  return overrides;
}

function memcacheTemplateCommand(entry, vars, path, storage) {
  const overrides = memcacheOverrides(entry);
  const policy = overrides.get(diskPolicyKey);
  const variable = policy && singleVariable(policy);
  if (variable && Object.hasOwn(vars, variable) && !["true", "false"].includes(vars[variable]))
    fail("set " + variable + " to true or false for " + entry.id);
  const args = entry.memcache_template
    ? [entry.memcache_template, ...[...overrides].map(([key, value]) => template(key + "=" + value, vars, true))]
    : entry.text.trimEnd().split(/\r?\n/).map((line) => template(line, vars, true));
  return [
    ...(variable && !Object.hasOwn(vars, variable) ? [
      "case " + template(policy, vars, true) + " in true|false) ;; *) echo 'Set " + diskPolicyKey + " to true or false' >&2; exit 1 ;; esac",
    ] : []),
    "python3 - " + [path, ...args].join(" \\\n  ") + " <<'PY'", createMemcacheConfig(storage, entry.memcache_template), "PY"];
}

// Authored commands retain their quoting and shell syntax. Pass site values as
// data before the command, so a dollar sign or a quote cannot change the script.
function bindShellCommand(command, vars) {
  const names = unique(Array.from(command.matchAll(reference), (m) => m.groups.name || m.groups.plain));
  const exports = names.filter((name) => Object.hasOwn(vars, name))
    .map((name) => "export " + name + "=" + quote(vars[name]));
  return [...exports, command].join("\n");
}

// References in serialized JSON occur inside strings. Encode each replacement
// for JSON separately from quoting it for the shell. Values from the invoking
// shell are only known at runtime, so pass them to its JSON encoder as argv.
function renderJsonConfig(body, vars, args) {
  const escape = (text) => args ? text.replaceAll("%", "%%") : text;
  return escape(body).replace(reference, (ref, ...match) => {
    const { plain, name = plain } = match.at(-1);
    if (Object.hasOwn(vars, name)) return escape(JSON.stringify(template(ref, vars)).slice(1, -1));
    if (!args) return ref;
    args.push(template(ref, vars, true));
    return "%s";
  });
}

function jsonConfigWriter(body, vars, path) {
  const args = [];
  const format = renderJsonConfig(body, vars, args);
  // A serialized JSON string contains no literal newline, so its data cannot
  // terminate this quoted heredoc. Only runtime replacements need an encoder.
  const writer = args.length ? "python3 -c 'import json, sys\n"
    + "sys.stdout.write(sys.stdin.read() % tuple(json.dumps(v, ensure_ascii=False)[1:-1] for v in sys.argv[1:]))' "
    + args.join(" ") : "cat";
  return writer + " > " + path + " <<'JSON'\n" + (args.length ? format : format.replaceAll("%%", "%")) + "\nJSON";
}

function poolConfigCommand(entry, body, vars, path, pathVariable, storage, defaults) {
  const bound = (name) => Object.hasOwn(vars, name);
  const required = unique([...requiredVariables(entry.path), ...requiredVariables(body)]);
  return [
    ...commentLines(entry.warning), ...commentLines(entry.note), "set -eu",
    ...defaults,
    ...(pathVariable && !entry.default && !bound(pathVariable)
      ? [': "${' + pathVariable + ':?Export this path or set it in the Endpoints panel before pasting}"'] : []),
    ...required.filter((name) => !bound(name) && name !== pathVariable)
      .map((name) => ': "${' + name + ':?Set this value in the Endpoints panel or export it before pasting}"'),
    ...(entry.memcache_template !== undefined ? memcacheTemplateCommand(entry, vars, path, storage) : [
      'mkdir -p "$(dirname ' + path + ')"',
      entry.content != null ? jsonConfigWriter(body, vars, path) : "printf '%s\\n' " + template(body, vars, true) + " > " + path,
    ]),
  ].join("\n");
}

function poolContainerVolumes(host, meta) {
  const { add, volumes } = ascendMountTable(`pd_launch: container on ${host.host}`);
  for (const volume of ascendHostMounts(meta)) add(volume, "hardware");
  for (const volume of host.volumes || []) add(volume, "pool preset");
  add(meta.cacheMount || "~/.cache/huggingface:/root/.cache/huggingface", "model cache");
  return volumes().map((volume) => "-v " + volume);
}

// `docker run` for one pool host. The image and NPU flags come from the page's
// Docker metadata; the preset adds only what pooling needs on top of them.
export function poolContainerCommand(host, meta) {
  if (!meta?.image || !meta.isNpu) return null;
  const hostIpc = host.ipc === "host" || (!host.shm_size && meta.ipc === "host");
  const hardwareDevices = new Set(ascendDeviceNodes(meta));
  const flags = [
    ascendDockerFlags(meta, []),
    "--net=host",
    hostIpc ? "--ipc=host" : "--shm-size=" + (host.shm_size || meta.shmSize || "16g"),
    ...(host.devices || []).filter((device) => !hardwareDevices.has(device)).map((device) => "--device " + device),
    ...poolContainerVolumes(host, meta),
    ...(host.passthrough_env || []).map((name) => "-e " + name),
  ];
  return [
    ...commentLines(host.note),
    // An unset variable would otherwise become an empty mount or device path.
    ...(host.required?.length ? ["set -eu", ...host.required
      .map((name) => ': "${' + name + ':?Set this value in the Endpoints panel or export it on the host before pasting}"')] : []),
    "export IMAGE=" + quote(meta.image),
    'export NAME="' + (host.name || "vllm-ascend-pool") + '"',
    ...(host.host_prep ? [host.host_prep, ""] : []),
    "# Check that all host devices exist and each mount source is the expected file or directory.",
    "# Docker -v can create a directory for a missing host path.",
    'docker run -it --name "$NAME" \\',
    ...flags.map((flag) => "  " + flag + " \\"),
    '  "$IMAGE" bash',
  ].join("\n");
}

// Resolves each host's container command once the Docker metadata is known.
// `metaForDevices` keeps the container on the NPUs its workers use.
export function attachPoolContainers(pdLaunch, dockerMeta, metaForDevices) {
  const container = pdLaunch?.steps?.container;
  if (!container) return pdLaunch;
  return { ...pdLaunch, steps: { ...pdLaunch.steps, container: { ...container,
    hosts: container.hosts.map((source) => {
      const host = { ...source, note: container.note };
      return { ...host, command: poolContainerCommand(host, metaForDevices(dockerMeta, host.npu_ids.length ? host.npu_ids : undefined)) };
    }) } } };
}
export function validateAscendPoolLaunch(preset, hardware, architecture) {
  const layout = preset.pd_launch;
  if (!layout) return;
  const selection = preset.select || {};
  const routers = ascendPdRouters(preset, hardware);
  if (!isAscendPoolOption(selection.kv_offload) || !routers.length)
    fail("requires an Ascend Store backend and Ascend PD router/connector on Huawei hardware");
  if (selection.frontend && selection.frontend !== "python") fail("requires the Python frontend");
  if (selection.dcp != null && preset.roles?.decode?.dcp != null && selection.dcp !== preset.roles.decode.dcp)
    fail("select.dcp conflicts with roles.decode.dcp");
  if (Object.hasOwn(layout, "memcache_storage") &&
      (selection.kv_offload !== "ascend_store_memcache" || !["dram", "ssd"].includes(layout.memcache_storage))) {
    fail("memcache_storage must be dram or ssd on a Memcache preset");
  }
  if (layout.memcache_client_only !== undefined &&
      (typeof layout.memcache_client_only !== "boolean" || selection.kv_offload !== "ascend_store_memcache" ||
       (layout.memcache_client_only && layout.memcache_storage !== "dram"))) {
    fail("memcache_client_only requires a Memcache preset with DRAM-only clients");
  }
  const { hosts, proxy, stages } = layout;
  if (!Array.isArray(hosts) || !hosts.length || hosts.some((h) => typeof h !== "string" || !validName.test(h)) || unique(hosts).length !== hosts.length)
    fail("hosts must be unique physical host IDs");
  if (!hosts.includes(proxy?.host) || !tcpPort(preset.router_port)) fail("proxy host or router_port is invalid");
  if (proxy.bind != null && !validBind(proxy.bind, hosts))
    fail("proxy.bind requires a valid IP, hostname, or declared host reference");
  const motorBind = preset.coordinator?.bind ?? proxy.bind;
  if (routers.includes("motor") && motorBind != null && !validBind(motorBind, hosts, true))
    fail("Motor bind requires an IPv4 address or declared host reference");
  // Point deltas only apply supported role settings. Check the authored point
  // as well, so an independent service list cannot silently disappear on merge.
  const selectedPoint = preset.points?.[preset.point];
  for (const role of roles) {
    if (preset.roles?.[role]?.instances !== undefined || selectedPoint?.roles?.[role]?.instances !== undefined)
      fail("roles." + role + ".instances declares independent services; use processes for a pooled role");
  }
  validatePoolSteps(preset, backends[selection.kv_offload]);
  if (layout.model_path != null && (typeof layout.model_path !== "string"
      || !/^(?:\/|\${[A-Za-z_][A-Za-z0-9_]*}(?:\/|$))/.test(layout.model_path)))
    fail("model_path must be absolute or start with a container variable");
  const unset = layout.unset_env || [];
  if (!Array.isArray(unset) || unset.some((name) => typeof name !== "string" || !envName.test(name)) || unique(unset).length !== unset.length)
    fail("unset_env must contain unique environment names");
  const essential = new Set(["PYTHONHASHSEED", "ASCEND_RT_VISIBLE_DEVICES", "HCCL_IF_IP", "VLLM_HOST_IP",
    selection.kv_offload === "ascend_store_mooncake" ? "MOONCAKE_CONFIG_PATH" : "MMC_LOCAL_CONFIG_PATH",
    ...hosts.map(poolHostVariable), ...requiredVariables(layout.model_path)]);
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
  const serving = new Set(["proxy"]);
  const groupsByProcess = new Map();
  const usedHosts = new Set([proxy.host]);
  const devices = new Map(), ports = new Map(), ipc = new Map();
  reserve(ports, proxy.host + ":" + preset.router_port, "proxy");
  validateCoordinator(preset, hardware);
  reserveCoordinatorPorts(ports, preset);
  for (const role of roles) {
    const cfg = preset.roles?.[role];
    if (!cfg || !positive(cfg.tp) || !positive(cfg.pp ?? 1) || !positive(cfg.pcp ?? 1) || !cfg.processes?.length)
      fail(role + " requires positive TP, PP, PCP and at least one process");
    const dcp = roleDcp(preset, role);
    const pcp = cfg.pcp ?? 1;
    if (!supportsDcpSize({ tp: cfg.tp, pcp }, dcp)) {
      fail(role + (pcp === 1 ? ": DCP must divide TP" : ": DCP must be 1, PCP or TP × PCP"));
    }
    if (role === "decode" && pcp > 1) fail("decode cannot set PCP");
    if (!["tp", "tep", "dep"].includes(cfg.parallelism)) fail(role + " requires an explicit parallelism");
    if (cfg.rank_arg && !["rank", "start_rank"].includes(cfg.rank_arg)) fail(role + ".rank_arg is invalid");
    if (cfg.data_parallel_lb === "internal" && cfg.rank_arg === "rank") fail(role + ": internal DP peers use start_rank");
    const leaders = cfg.processes.filter((worker) => !worker.group || worker.node_rank === 0);
    const roleGroup = cfg.processes.find((worker) => worker.group)?.group;
    if (roleGroup && cfg.processes.some((worker) => worker.group !== roleGroup))
      fail(role + ": a pool role supports a single model-parallel replica; independent services need separate instances");
    if (!cfg.rank_arg && leaders.length > 1)
      fail(role + " needs rank_arg for multiple DP processes");
    const ranks = new Map();
    for (const worker of cfg.processes) {
      const where = role + "." + worker.id;
      if (typeof worker.id !== "string" || !validName.test(worker.id) || ids.has(worker.id)) fail(where + ": duplicate or invalid ID");
      ids.add(worker.id);
      if (!hosts.includes(worker.host)) fail(where + ": unknown host");
      usedHosts.add(worker.host);
      const group = groupMembers(cfg.processes, worker);
      if (worker.group != null) {
        if (typeof worker.group !== "string" || !validName.test(worker.group) || group.length < 2
            || !Number.isSafeInteger(worker.node_rank) || worker.node_rank < 0 || worker.node_rank >= group.length
            || unique(group.map((i) => i.node_rank)).length !== group.length
            || unique(group.map((i) => i.host)).length !== group.length
            || group.some((i) => i.dp_start !== worker.dp_start || i.local_dp !== worker.local_dp))
          fail(where + ": group members need unique hosts, node ranks 0..nnodes-1, and the same DP range");
        if (worker.node_rank > 0 && !worker.headless) fail(where + ": a model-parallel follower must be headless");
        groupsByProcess.set(worker.id, group);
      } else if (worker.node_rank != null) fail(where + ": node_rank requires a group");
      if (worker.headless && !worker.group && (cfg.data_parallel_lb !== "internal" || cfg.rank_arg !== "start_rank" || worker.dp_start === 0))
        fail(where + ": a headless DP peer needs internal load balancing and a nonzero start rank");
      if (cfg.data_parallel_lb === "internal" && worker.dp_start > 0 && !worker.headless)
        fail(where + ": nonzero internal DP peers must be headless");
      if (!Number.isSafeInteger(worker.dp_start) || worker.dp_start < 0 || !positive(worker.local_dp)
          || (cfg.rank_arg === "rank" && worker.local_dp !== 1)) fail(where + ": invalid DP range");
      if (!Array.isArray(worker.devices) || worker.devices.length * group.length !== cfg.tp * (cfg.pp ?? 1) * (cfg.pcp ?? 1) * worker.local_dp)
        fail(where + ": devices across the group must match TP × PP × PCP × local_dp");
      for (const device of worker.devices) {
        if (!Number.isInteger(device) || device < 0 || device >= hardware.gpu_count) fail(where + ": device out of range");
        reserve(devices, worker.host + ":" + device, where);
      }
      if ((!worker.headless || worker.http_port != null) && (!positive(worker.http_port) || !tcpPort(worker.http_port)))
        fail(where + ": invalid HTTP port");
      // Ascend's supervisor includes PCP in each child's device slice.
      if (worker.http_ports != null && (worker.headless || worker.group || cfg.rank_arg === "rank" || cfg.data_parallel_lb === "internal"
          || worker.local_dp < 2 || !Array.isArray(worker.http_ports) || worker.http_ports.length !== worker.local_dp
          || worker.http_ports.some((p, index) => p !== worker.http_port + index || !tcpPort(p))))
        fail(where + ": multi-port external DP needs one consecutive HTTP port per local rank starting at http_port");
      if (worker.kv_port != null && !tcpPort(worker.kv_port)) fail(where + ": invalid KV port");
      for (const port of poolHttpPorts(worker)) reserve(ports, worker.host + ":" + port, where + ".http_port");
      if (!worker.headless) serving.add(worker.id);
      for (let rank = worker.dp_start; rank < worker.dp_start + worker.local_dp; rank++) {
        if (!worker.group || worker.node_rank === 0) reserve(ranks, rank, where);
      }
    }
    if (Math.max(...ranks.keys()) !== ranks.size - 1) fail(role + ": DP rank ranges must cover 0..DP-1");
    if (cfg.dp != null && cfg.dp !== ranks.size) fail(role + ": declared dp must match the DP ranks covered by processes");
    if (ranks.size > 1 && cfg.processes.some((worker) => worker.group)) {
      // The documented --nnodes world is a single DP1 replica. A distributed
      // DP rank changes nnodes_within_dp and needs a different node mapping.
      fail(role + ": a model-parallel group spanning hosts requires DP1");
    }
    if (!cfg.processes.some((worker) => !worker.headless)) fail(role + " requires a serving endpoint");
    if (cfg.processes.some((worker) => worker.http_ports && ranks.size % worker.local_dp)) fail(role + ": external multi-port local_dp must divide global DP");
    if (cfg.nodes != null && cfg.nodes !== unique(cfg.processes.map((i) => i.host)).length) fail(role + ".nodes conflicts with the physical layout");
    checkRendezvous(preset, role, cfg.processes, (worker) => [...(preset.args || []), ...(cfg.args || []), ...(worker.args || [])]);
  }
  const topology = topologyOf(preset, architecture), protocols = new Set(), storeWorkers = new Set();
  let unresolvedConnector = false;
  for (const role of roles) {
    const cfg = preset.roles[role];
    for (const worker of cfg.processes) {
      const layers = [preset, cfg, worker];
      const args = layers.flatMap((entry) => entry.args || []);
      const env = explicitPoolEnv(preset, cfg, worker);
      for (const field of [...args, ...Object.values(env)]) {
        for (const name of requiredVariables(field)) essential.add(name);
      }
      reserveControlPorts(ports, role, worker, topology[role], args);
      const value = cliValue(args, "--kv-transfer-config");
      // Defaults and JSON patch operations depend on the assembled catalog.
      // The final argv check in renderAscendPoolLaunch covers those cases.
      if (value == null || layers.some((entry) => Object.keys(entry.json_args || {})
          .some((key) => key.replaceAll("_", "-") === "--kv-transfer-config"))) {
        unresolvedConnector = true;
        continue;
      }
      let input;
      try { input = JSON.parse(value); }
      catch { fail(worker.id + ": invalid --kv-transfer-config JSON"); }
      const config = poolConnector(backends[selection.kv_offload], role, worker, input, topology, protocols, storeWorkers);
      checkListeners(ports, ipc, config, worker, topology[role], env);
    }
  }
  for (const name of unset) if (essential.has(name)) fail("unset_env conflicts with required variable " + name);
  if (!unresolvedConnector && !storeWorkers.size) fail("a pool launch requires at least one process with AscendStoreConnector");
  // If every connector depends on defaults or JSON edits, only the final
  // worker argv can establish the live protocol. Still validate the proxy.
  const proxyBind = routers.includes("ascend") ? proxy.bind : motorBind;
  checkProxyMode(layout, proxyBind, unresolvedConnector && !protocols.size ? null : protocols);
  if (preset.coordinator?.bind != null && protocols.has(layerwisePush))
    checkLayerwiseBind(layout, motorBind);
  if (usedHosts.size !== hosts.length) fail("every declared host must be used");
  if (stages === undefined) return;
  const started = new Set();
  if (!Array.isArray(stages) || !stages.length) fail("stages must be a nonempty array");
  for (const stage of stages) {
    if (stage.start != null && !Array.isArray(stage.start)) fail("stage.start must be an array of IDs");
    if (!stage.start?.length && !stage.wait) fail("each stage needs start or wait");
    for (const id of stage.start || []) {
      if (!ids.has(id) || started.has(id)) fail("unknown or repeated stage target: " + id);
      started.add(id);
    }
    const wait = stage.wait;
    if (wait == null) continue;
    const ready = wait === "http_ready" ? stage.start?.filter((id) => serving.has(id)) : wait.http_ready;
    if (Array.isArray(ready) && ready.length && ready.every((id) => started.has(id) && serving.has(id)
        && (groupsByProcess.get(id) || []).every((peer) => started.has(peer.id)))) continue;
    if (started.has(wait.process) && typeof wait.log_contains === "string" && wait.log_contains.trim()) continue;
    fail("invalid readiness condition or reference to a process that has not started");
  }
  const lastStart = stages.filter((s) => s.start?.length).at(-1)?.start;
  if (started.size !== ids.size || lastStart?.length !== 1 || lastStart[0] !== "proxy")
    fail("stages must start all processes once and finish with the proxy");
}

export function poolRoleMeta(preset, role, rank = 0) {
  const cfg = preset.roles[role];
  const hosts = unique(cfg.processes.map((i) => i.host));
  const currentNode = Math.max(0, Math.min(hosts.length - 1, Number.isInteger(rank) ? rank : 0));
  const local = cfg.processes.filter((i) => i.host === hosts[currentNode]);
  return { nodes: hosts.length, parallelism: cfg.parallelism, tp: cfg.tp, pp: cfg.pp ?? 1, pcp: cfg.pcp ?? 1, dcp: roleDcp(preset, role),
    dpSize: Math.max(...cfg.processes.map((i) => i.dp_start + i.local_dp)), dpLocal: local.reduce((n, i) => n + i.local_dp, 0),
    poolGpus: cfg.processes.reduce((n, i) => n + i.devices.length, 0), currentNode,
    startRank: Math.min(...local.map((i) => i.dp_start)), internalDp: cfg.data_parallel_lb === "internal" || (!cfg.rank_arg && !cfg.processes.some((i) => i.http_ports)) };
}

export function poolProcessFlags(preset, role, worker) {
  const cfg = preset.roles[role], meta = poolRoleMeta(preset, role);
  const flags = ["--tensor-parallel-size", String(meta.tp),
    "--pipeline-parallel-size", String(meta.pp)];
  if (worker.http_port != null) flags.unshift("--port", String(worker.http_port));
  if (meta.pcp > 1) flags.push("--prefill-context-parallel-size", String(meta.pcp));
  if (meta.dcp > 1) flags.push("--decode-context-parallel-size", String(meta.dcp));
  if (worker.group) {
    const members = groupMembers(cfg.processes, worker);
    const head = members.find((peer) => peer.node_rank === 0);
    flags.push("--nnodes", String(members.length), "--node-rank", String(worker.node_rank), "--master-addr", "$" + poolHostVariable(head.host));
  }
  if (meta.dpSize > 1) flags.push("--data-parallel-size", String(meta.dpSize));
  if (meta.dpSize > 1 && meta.nodes > 1) {
    const head = cfg.processes.find((worker) => worker.dp_start === 0);
    flags.push("--data-parallel-address", "$" + poolHostVariable(head.host));
  }
  if (cfg.rank_arg || worker.http_ports) flags.push("--data-parallel-size-local", String(worker.local_dp));
  if (worker.http_ports) {
    flags.push("--data-parallel-start-rank", String(worker.dp_start), "--data-parallel-multi-port-external-lb");
  } else if (cfg.rank_arg && !(cfg.data_parallel_lb === "internal" && worker.dp_start === 0)) {
    flags.push(cfg.rank_arg === "rank" ? "--data-parallel-rank" : "--data-parallel-start-rank", String(worker.dp_start));
  }
  if (worker.headless) flags.push("--headless");
  if (cfg.parallelism !== "tp") flags.push("--enable-expert-parallel");
  return flags;
}

// The argv is safe to pass to execve directly. Only references in author-owned
// templates expand in the shell; operator input is always one literal argument.
// Besides plain references, allow an empty default or the same variable with
// optional path separators: ${VAR:-}, ${VAR:+:${VAR}}, ${VAR:+$VAR:}.
const reference = /\$(?<plain>[A-Za-z_]\w*)|\$\{(?<name>[A-Za-z_]\w*)(?<modifier>:-|:\+(?<before>:?)\$(?:\k<name>|\{\k<name>\})(?<after>:?))?\}/g;
function* requiredVariables(value) {
  for (const match of String(value).matchAll(reference)) {
    const { plain, name, modifier } = match.groups;
    if (!modifier) yield name || plain;
  }
}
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
    const { plain, name = plain, modifier, before = "", after = "" } = match.groups;
    if (Object.hasOwn(bindings, name)) {
      const bound = String(bindings[name]);
      pieces.push(literal(bound && before + bound + after));
    } else {
      const expansion = modifier ? match[0] : "${" + name + "}";
      pieces.push(shell ? '"' + expansion + '"' : match[0]);
    }
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length || !pieces.length) pieces.push(literal(text.slice(cursor)));
  return pieces.join("");
}
function shellCommand(argv) { return argv.map(quote).join(" "); }

// Keep each option beside its arguments on the model page. Quote each token
// before joining so user-provided addresses and paths stay literal.
function workerLaunchCommand(argv, bindings) {
  const lines = [];
  for (const arg of argv) {
    const value = template(arg, bindings, true);
    if (!lines.length || /^--?[a-z]/i.test(arg)) lines.push(value);
    else lines[lines.length - 1] += " " + value;
  }
  return "exec " + lines.join(" \\\n  ");
}

const ssdWarning = "WARNING — With force_new_disk=true (the SDK default), LocalService clears the configured SSDs on every start. " +
  "Use dedicated cache devices and new config paths. Stop if file creation fails. " +
  "To restart without clearing disks, set ubsio.standalone.force_new_disk=false in each SSD LocalService INI " +
  "and select Use existing pool. This does not guarantee cache recovery.";

function newLocalCheck(file, bindings = null) {
  // A worker or provider has already exported its path. A host preflight
  // instead resolves each declared path in the caller's environment.
  const source = bindings ? file.path : "$MMC_LOCAL_CONFIG_PATH";
  const path = bindings ? template(source, bindings, true) : '"$MMC_LOCAL_CONFIG_PATH"';
  if (file.storage !== "ssd") return newDramCheck(path, file.storage === "client");
  // A preset can prepare only MetaService or a subset of the hosts.
  if (!file.prepared) return makeCheck([source], bindings || {}, "ssd");
  return "# " + ssdWarning + "\ntest -f " + path + " && test -r " + path + " && test -s " + path +
    ' || { echo "Expected a readable LocalService config at" ' + path + ' >&2; exit 1; }';
}

const ssdGuard = `import re, sys
from pathlib import Path
key = "${diskPolicyKey}"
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

function makeCheck(paths, bindings, storage) {
  const guard = storage === "dram" || storage === "client" ? `import re, sys
from pathlib import Path
${memoryConfigCheck(storage)}for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        check_memory_config(path, list(config))
` : ssdGuard;
  return "python3 - " + unique(paths).map((p) => template(p, bindings, true)).join(" ") + " <<'PY'\n" + guard + "PY";
}

function explicitPoolEnv(preset, role, worker) {
  const env = applyEnvLayer({}, preset);
  applyEnvLayer(env, role);
  return Object.assign(env, worker.env);
}

function processEnv(preset, role, worker, env, unset) {
  const local = "$" + poolHostVariable(worker.host);
  const perRoleHosts = unique(preset.roles[role].processes.map((i) => i.host));
  const values = { ...env };
  if (unset.length) {
    // Re-export explicit settings after the shared unset, respecting later removals.
    const explicit = explicitPoolEnv(preset, preset.roles[role], worker);
    for (const key of unset) {
      if (explicit[key] == null) delete values[key];
      else if (Object.hasOwn(values, key)) values[key] = explicit[key];
    }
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
  const devices = worker.devices.join(",");
  if (values.ASCEND_RT_VISIBLE_DEVICES != null && String(values.ASCEND_RT_VISIBLE_DEVICES) !== devices)
    fail(role + "." + worker.id + ": ASCEND_RT_VISIBLE_DEVICES conflicts with its process layout");
  values.ASCEND_RT_VISIBLE_DEVICES = devices;
  return values;
}

const ownedArgs = new Set(["--port", "--tensor-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size",
  "--decode-context-parallel-size", "--dcp-comm-backend",
  "--data-parallel-size", "--data-parallel-size-local", "--data-parallel-rank", "--data-parallel-start-rank",
  "--data-parallel-multi-port-external-lb", "--data-parallel-external-lb", "--data-parallel-hybrid-lb",
  "--headless", "--nnodes", "--node-rank"]);
export function verifyPoolProcessFlags(preset, role, worker, flags) {
  const required = poolProcessFlags(preset, role, worker);
  const expected = new Map([["--prefill-context-parallel-size", "1"], ["--decode-context-parallel-size", "1"],
    ["--data-parallel-size", "1"], ["--data-parallel-size-local", String(worker.local_dp)]]);
  if (roleDcp(preset, role) > 1 && ["ag_rs", "a2a"].includes(flags.get("--dcp-comm-backend")))
    expected.set("--dcp-comm-backend", flags.get("--dcp-comm-backend"));
  const switches = new Set(["--headless", "--data-parallel-multi-port-external-lb"]);
  for (const [i, flag] of required.entries()) {
    if (ownedArgs.has(flag)) expected.set(flag, switches.has(flag) ? true : required[i + 1]);
  }
  for (const key of ownedArgs) {
    if (flags.has(key) && (!expected.has(key) || (!switches.has(key) && String(flags.get(key)) !== expected.get(key))))
      fail(role + "." + worker.id + ": " + key + " conflicts with its process layout");
  }
  for (const key of required.filter((flag) => ownedArgs.has(flag))) if (!flags.has(key)) fail(role + "." + worker.id + ": missing " + key);
}

export function singleEnginePoolConnector(preset) {
  return { kv_connector: "AscendStoreConnector", kv_role: "kv_both",
    kv_connector_extra_config: { backend: backends[preset.select.kv_offload], ...preset.single_engine_pool.extra_config } };
}

// Run inside a prepared container. Export the exact environment and check the
// same LocalService file the engine will open, before replacing Bash with vLLM.
export function renderSingleEnginePool(preset, argv, env, poolInputs = {}) {
  const pool = preset.single_engine_pool;
  const backend = preset.select.kv_offload;
  const memcache = backend === "ascend_store_memcache";
  const configPath = memcache ? "MMC_LOCAL_CONFIG_PATH" : "MOONCAKE_CONFIG_PATH";
  if (!env[configPath]) throw new RangeError("single_engine_pool: missing " + configPath);
  const transferFlags = argv.filter((token) => /^--kv[-_]transfer[-_]config(?:=|$)/.test(token));
  let config;
  if (transferFlags.length === 1 && transferFlags[0] === "--kv-transfer-config") {
    try { config = JSON.parse(argv[argv.indexOf("--kv-transfer-config") + 1]); } catch { /* Report the required shape below. */ }
  }
  if (config?.kv_connector !== "AscendStoreConnector" || config.kv_role !== "kv_both"
      || config.kv_connector_extra_config?.backend !== backends[backend])
    throw new RangeError("single_engine_pool requires one --kv-transfer-config with a standalone AscendStoreConnector, kv_role=kv_both and the selected backend");
  if (config.kv_connector_extra_config.use_layerwise !== undefined && typeof config.kv_connector_extra_config.use_layerwise !== "boolean")
    throw new RangeError("single_engine_pool: use_layerwise must be boolean");

  const variables = new Set();
  for (const value of [...Object.values(env), ...argv]) {
    for (const name of requiredVariables(value)) variables.add(name);
  }
  const inputs = [], bindings = {};
  for (const variable of variables) {
    const key = "hosts.engine." + variable;
    inputs.push({ key, variable, host: "engine", label: variable });
    const value = poolInputs[key] || poolInputs[variable];
    if (value != null && value !== "") bindings[variable] = String(value);
  }
  const lines = ["set -eu"];
  const resolvedEnv = {};
  for (const [name, value] of Object.entries(env)) {
    if (!envName.test(name)) throw new RangeError("single_engine_pool: invalid environment key " + name);
    resolvedEnv[name] = template(value, bindings);
    lines.push(poolEnvExport(name, value, bindings));
  }
  lines.push(memcache ? makeCheck(["$MMC_LOCAL_CONFIG_PATH"], {}, pool.memcache_storage)
    : 'test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }');
  const preflight = lines.join("\n");
  const launch = workerLaunchCommand(argv, bindings);
  const command = preflight + "\n" + launch;
  return { env: resolvedEnv, command, argv: ["bash", "-c", command], frontendRequired: "python",
    singleEnginePool: { backend, setup_url: pool.setup_url, ...(memcache && { memcache_storage: pool.memcache_storage ?? "ssd" }),
      inputs, preflight_command: preflight, launch_command: launch, serve_argv: argv.map((arg) => template(arg, bindings)) } };
}

function reserveCoordinatorPorts(ports, preset) {
  for (const port of coordinatorPorts(preset))
    reserve(ports, preset.pd_launch.proxy.host + ":" + port, "coordinator.config");
}

function poolRouter(preset, layout, bindings, protocols, proxy, motor) {
  const host = layout.proxy.host, bind = layout.proxy.bind ?? "0.0.0.0";
  const port = preset.router_port;
  const address = (id) => "$" + poolHostVariable(id);
  const target = { host, bind: template(bind, bindings), port };
  checkProxyMode(layout, target.bind, protocols);
  const endpoints = (processes) => processes.flatMap((worker) =>
    poolHttpPorts(worker).map((port) => ({ host: address(worker.host), port })));

  if (motor) {
    const layerwise = protocols.has(layerwisePush);
    if (layerwise && layout.proxy.mode !== "layerwise") checkLayerwiseBind(layout, target.bind);
    if (!validBind(target.bind, layout.hosts, true)) fail("Motor requires an IPv4 address for proxy.bind");
    // A fixed pool has one service per role, even when separate stages
    // launch its ranks. Preserve the authored process order for the workers.
    const group = (role) => {
      const ranked = [...preset.roles[role].processes].sort((a, b) => a.dp_start - b.dp_start);
      return endpoints(ranked).map(({ host, port }) => {
        const ip = template(host, bindings);
        if (ip !== host && !validBind(ip, [], true)) fail("Motor requires an IPv4 address for " + host);
        return { host: ip, port };
      });
    };
    return { ...target, ...buildMotorRouter({ motor, host: target.bind, port, layerwise, coordinator: preset.coordinator,
      prefill: [group("prefill")], decode: [group("decode")] }) };
  }

  const endpointArgs = roles.flatMap((role) => {
    const label = role === "prefill" ? "prefiller" : "decoder";
    const workers = endpoints(preset.roles[role].processes);
    return ["--" + label + "-hosts", ...workers.map((e) => e.host),
      "--" + label + "-ports", ...workers.map((e) => String(e.port))];
  });
  const script = layout.proxy.mode === "layerwise" ? proxy.layerwise_script : proxy.script;
  if (!script) fail("missing proxy script for the selected mode");
  const argv = ["python", script, "--host", bind, "--port", String(port), ...endpointArgs, ...(layout.proxy.args || [])];
  return { host, bind: target.bind, label: proxy.display_name, port, argv: argv.map((x) => template(x, bindings)),
    command: argv.map((x) => template(x, bindings, true)).join(" ") };
}

export function renderAscendPoolLaunch({ preset, pdNodes, poolInputs = {}, build, proxy, motor, selectedConnector, architecture }) {
  const layout = preset.pd_launch, backend = backends[preset.select.kv_offload];
  const configPath = backend === "memcache" ? "MMC_LOCAL_CONFIG_PATH" : "MOONCAKE_CONFIG_PATH";
  const hasMemcacheSteps = backend === "memcache" && !!(layout.pool_config?.length || layout.pool_service?.length);
  const canCreatePool = !!layout.pool_config?.length && layout.pool_config.every((entry) => entry.memcache_template !== undefined);
  const poolMode = hasMemcacheSteps ? (poolInputs.pool_mode === "new" && canCreatePool ? "new" : "existing") : undefined;
  const unset = layout.unset_env || [];
  const storeUnset = backend === "mooncake" ? unique(["MOONCAKE_MASTER", "MOONCAKE_GLOBAL_SEGMENT_SIZE", ...unset]) : unset;
  const bindings = {}, inputs = [];
  for (const host of layout.hosts) {
    const variable = poolHostVariable(host);
    const key = "hosts." + host + ".address";
    const value = poolInputs[key] || poolInputs[variable];
    if (value) bindings[variable] = value;
    inputs.push({ key, host, variable, label: host + " address" });
  }
  const normalize = (value, host) => normalizeHostRefs(value, host, preset);
  for (const [key, value] of Object.entries(poolInputs)) {
    if (/^[A-Z_][A-Z0-9_]*$/.test(key) && value !== "" && value != null) bindings[key] = String(value);
  }
  const hostBindings = new Map(layout.hosts.map((host) => [host, { ...bindings }]));
  const siteFields = new Set(inputs.map((field) => field.key));
  const hostVariables = new Set(layout.hosts.map(poolHostVariable));
  function collectSiteFields(host, values, exportedVariable) {
    for (const value of values) for (const variable of requiredVariables(value)) {
      const key = "hosts." + host + "." + variable;
      if (variable === exportedVariable || hostVariables.has(variable) || siteFields.has(key)) continue;
      siteFields.add(key);
      inputs.push({ key, host, variable, label: variable });
      if (poolInputs[key]) hostBindings.get(host)[variable] = String(poolInputs[key]);
    }
  }
  const configDefaults = new Map(layout.hosts.map((host) => [host, new Map()]));
  for (const entry of layout.pool_config || []) {
    const name = singleVariable(entry.path);
    if (!name || !entry.default) continue;
    for (const host of configHosts(preset, entry)) {
      const defaults = configDefaults.get(host);
      if (defaults.has(name) && defaults.get(name) !== entry.default)
        fail("conflicting defaults for " + name + " on " + host);
      defaults.set(name, entry.default);
    }
  }
  // Each step runs in a separate shell. Apply only defaults for paths it reads
  // on this host; an explicit site binding already supplies the path literally.
  function pathDefaultExports(host, values) {
    const defaults = configDefaults.get(host), vars = hostBindings.get(host);
    const names = unique(values.flatMap((value) => [...requiredVariables(value)]));
    return names.filter((name) => defaults.has(name) && !Object.hasOwn(vars, name))
      .map((name) => "export " + name + '="${' + name + ":-" + defaults.get(name) + '}"');
  }
  const workers = [], localFiles = new Map(layout.hosts.map((host) => [host, new Map()]));
  function addLocalFile(host, path, storage = "ssd") {
    collectSiteFields(host, [path]);
    const files = localFiles.get(host);
    const destination = template(path, hostBindings.get(host), true);
    if (files.has(destination) && files.get(destination).storage !== storage) fail("conflicting Memcache storage modes on " + host + " at " + destination);
    files.set(destination, { path, storage });
  }
  const ports = new Map([[layout.proxy.host + ":" + preset.router_port, "proxy"]]);
  if (motor) reserveCoordinatorPorts(ports, preset);
  const ipc = new Map(), topology = topologyOf(preset, architecture), protocols = new Set(), storeWorkers = new Set();
  for (const role of roles) for (const worker of preset.roles[role].processes) {
    const base = build(role, worker);
    const serve = [...base.argv];
    if (layout.model_path != null) serve[2] = layout.model_path;
    const at = serve.lastIndexOf("--kv-transfer-config");
    if (at < 0) fail(role + "." + worker.id + ": missing transfer connector");
    const connector = poolConnector(backend, role, worker, JSON.parse(serve[at + 1]), topology, protocols, storeWorkers);
    serve[at + 1] = JSON.stringify(connector);
    const argv = serve.map((token) => normalize(token, worker.host));
    const usesStore = storeWorkers.has(worker.id);
    const env = Object.fromEntries(Object.entries(processEnv(preset, role, worker, base.env, usesStore ? storeUnset : unset)).map(([k, v]) => [k, normalize(v, worker.host)]));
    if (usesStore) {
      if (!env[configPath]) fail(role + "." + worker.id + ": missing " + configPath);
      if (backend === "memcache") addLocalFile(worker.host, env[configPath], layout.memcache_client_only ? "client" : layout.memcache_storage);
    } else {
      delete env[configPath];
    }
    collectSiteFields(worker.host, [...Object.values(env), ...argv]);
    for (const port of poolHttpPorts(worker)) reserve(ports, worker.host + ":" + port, worker.id + ".http_port");
    const resolvedEnv = Object.fromEntries(Object.entries(env).map(([k, v]) => [k, template(v, hostBindings.get(worker.host))]));
    reserveControlPorts(ports, role, worker, topology[role], argv);
    checkListeners(ports, ipc, connector, worker, topology[role], resolvedEnv);
    workers.push({ ...worker, role, argv, env });
  }
  if (!storeWorkers.size) fail("a pool launch requires at least one process with AscendStoreConnector");
  for (const role of roles) {
    checkRendezvous(preset, role, workers.filter((worker) => worker.role === role), (worker) => worker.argv,
      (value, host) => template(value, hostBindings.get(host)));
  }
  const providers = new Map();
  for (const service of layout.pool_service || []) {
    if (!service.memcache_config) continue;
    const config = layout.pool_config.find((file) => file.id === service.memcache_config);
    const path = normalize(config.path, service.host);
    providers.set(service.id, path);
    addLocalFile(service.host, path, service.memcache_storage);
  }
  // Steps before the workers. Unbound `$VAR` references stay in the command
  // for the Endpoints panel or the pasting shell to supply.
  const steps = {};
  if (layout.container) {
    const spec = layout.container;
    const hostPrep = poolMode === "existing" ? spec.reuse_host_prep : spec.host_prep;
    const options = Object.fromEntries(["shm_size", "ipc", "name"].filter((key) => spec[key] != null).map((key) => [key, spec[key]]));
    steps.container = { note: spec.note || "", ...options,
      hosts: layout.hosts.map((host) => {
        const vars = hostBindings.get(host);
        collectSiteFields(host, [hostPrep, ...(spec.volumes || []), ...(spec.devices || [])]);
        return { host, ...options,
          npu_ids: unique(workers.filter((worker) => worker.host === host).flatMap((worker) => worker.devices)).sort((a, b) => a - b),
          host_prep: bindShellCommand((hostPrep || "").trim(), vars),
          volumes: (spec.volumes || []).map((volume) => template(volume, vars, true)),
          devices: (spec.devices || []).map((device) => template(device, vars, true)),
          passthrough_env: spec.passthrough_env || [],
          // Variables the host shell must supply before `docker run`.
          required: unique([...[hostPrep, ...(spec.volumes || []), ...(spec.devices || [])]
            .flatMap((value) => [...requiredVariables(value)]), ...(spec.passthrough_env || [])])
            .filter((name) => !Object.hasOwn(vars, name)) };
      }) };
  }
  steps.config = [];
  const newPool = poolMode === "new";
  const hostFiles = new Map(layout.hosts.map((host) => [host, new Map()]));
  for (const file of poolMode === "existing" ? [] : layout.pool_config || []) {
    const raw = file.text != null ? file.text.trimEnd().replaceAll("\r\n", "\n") : JSON.stringify(file.content, null, 2);
    for (const host of configHosts(preset, file)) {
      const body = normalize(raw, host);
      const entry = { ...file, path: normalize(file.path, host), ...(file.text != null && { text: body }) };
      const variable = singleVariable(entry.path);
      collectSiteFields(host, [entry.path, body]);
      const vars = hostBindings.get(host);
      const path = template(entry.path, vars);
      const files = hostFiles.get(host);
      const target = template(entry.path, vars, true);
      const format = entry.content != null ? "json" : entry.memcache_template !== undefined ? "ini" : "text";
      const contents = format === "json" ? renderJsonConfig(body, vars) : template(body, vars);
      if (format === "ini" && (contents.includes("\r") || contents.split("\n").length !== body.split("\n").length))
        fail("pool_config." + entry.id + " requires single-line INI values");
      const previous = files.get(target);
      if (previous) {
        if (previous.contents !== contents || previous.source !== entry.memcache_template || previous.fallback !== entry.default)
          fail("conflicting pool_config files on " + host + " at " + path);
        continue;
      }
      files.set(target, { contents, source: entry.memcache_template, fallback: entry.default });
      const local = localFiles.get(host).get(target);
      if (newPool && local && entry.memcache_template !== "mmc-meta.conf") {
        local.prepared = true;
        if (local.storage === "ssd") entry.warning = ssdWarning;
      }
      const storage = local?.prepared && local.storage !== "ssd" ? local.storage : undefined;
      steps.config.push({ id: entry.id, label: entry.label || entry.id, host, hosts: [host], path, note: entry.note || "",
        ...(entry.warning && { warning: entry.warning }),
        format, file_content: contents, ...(entry.memcache_template && { memcache_template: entry.memcache_template }),
        ...(variable && entry.default && !Object.hasOwn(vars, variable) && { default_path: entry.default }),
        command: poolConfigCommand(entry, body, vars, target, variable, storage, pathDefaultExports(host, [entry.path, body])) });
    }
  }
  const preflight = [], hostChecks = new Map();
  for (const [host, files] of localFiles) {
    if (!files.size) continue;
    const vars = hostBindings.get(host);
    const checks = [];
    if (newPool) {
      for (const file of files.values()) checks.push(newLocalCheck(file, vars));
    } else {
      for (const tier of ["client", "dram", "ssd"]) {
        const paths = [...files.values()].filter((file) => file.storage === tier).map((file) => file.path);
        if (paths.length) checks.push(makeCheck(paths, vars, tier));
      }
    }
    hostChecks.set(host, checks.join("\n"));
    const paths = [...files.values()].map((file) => file.path);
    const script = ["set -eu", ...pathDefaultExports(host, paths), hostChecks.get(host)].join("\n");
    preflight.push({ host, paths: paths.map((path) => template(path, vars)), command: script, argv: ["bash","-c",script] });
  }
  steps.service = (poolMode === "existing" ? [] : layout.pool_service || []).map((entry) => {
    const vars = hostBindings.get(entry.host);
    const config = providers.get(entry.id);
    collectSiteFields(entry.host, [entry.command], config && "MMC_LOCAL_CONFIG_PATH");
    const description = [entry.description, entry.ready_when].filter(Boolean).join(" ");
    const lines = [...commentLines(entry.note), ...commentLines(entry.ready_when), ...pathDefaultExports(entry.host, [config || "", entry.command])];
    if (config) {
      const target = template(config, vars, true);
      lines.push("set -eu", "export MMC_LOCAL_CONFIG_PATH=" + target,
        newLocalCheck(localFiles.get(entry.host).get(target)));
    }
    const commandVars = { ...vars };
    if (config) delete commandVars.MMC_LOCAL_CONFIG_PATH;
    lines.push(bindShellCommand(entry.command, commandVars));
    return { id: entry.id, label: entry.label || entry.id, host: entry.host, description, note: entry.note || "", command: lines.join("\n") };
  });
  if (poolMode === "existing") {
    for (const [host, files] of localFiles) {
      if (!files.size) continue;
      const vars = hostBindings.get(host);
      for (const [index, { path: file, storage }] of [...files.values()].entries()) {
        const path = template(file, vars);
        steps.config.push({ id: "local-" + index, label: path.split("/").pop(), host, hosts: [host], path,
          command: ["set -eu", ...pathDefaultExports(host, [file]), makeCheck([file], vars, storage)].join("\n") });
      }
      const readiness = (layout.pool_service || []).filter((service) => providers.has(service.id) && service.host === host)
        .map((service) => service.ready_when).filter(Boolean);
      const paths = [...files.values()].map((file) => file.path);
      steps.service.push({ id: "check-" + host, host, label: "Check existing pool endpoints",
        description: ["Read the MetaService and ConfigStore addresses from each approved LocalService config.", ...readiness].join(" "),
        command: [...readiness.flatMap(commentLines), "set -eu", ...pathDefaultExports(host, paths), "python3 - " + paths.map((path) => template(path, vars, true)).join(" ") + " <<'PY'",
          checkMemcacheEndpoints, "PY"].join("\n") });
    }
  }
  const result = {};
  for (const role of roles) {
    const cfg = preset.roles[role];
    const hosts = unique(cfg.processes.map((i) => i.host));
    const node_commands = hosts.map((host, node_rank) => {
      const vars = hostBindings.get(host);
      const processes = workers.filter((w) => w.host === host && w.role === role).map((worker) => {
        const env = {}, lines = ["set -eu"];
        const usesStore = storeWorkers.has(worker.id);
        const workerUnset = usesStore ? storeUnset : unset;
        if (workerUnset.length) lines.push("unset " + workerUnset.join(" "));
        const checkedPaths = usesStore ? [...localFiles.get(host).values()].map((file) => file.path) : [];
        lines.push(...pathDefaultExports(host, [...Object.values(worker.env), ...checkedPaths]));
        if (usesStore && backend === "memcache") {
          // Check all host files before an export can change a sibling's path.
          // Resolve our path in that same environment, independent of YAML order.
          const path = worker.env[configPath];
          for (const name of requiredVariables(path)) {
            const value = worker.env[name];
            if (value != null && !isEnvPassthrough(name, value) && !Object.hasOwn(vars, name))
              fail(worker.id + ": set " + name + " as a host input, not a worker override of a Memcache config path");
          }
          if (!newPool) lines.push(hostChecks.get(host));
          lines.push(poolEnvExport(configPath, path, vars));
          if (newPool) lines.push(newLocalCheck(localFiles.get(host).get(template(path, vars, true))));
        }
        for (const [key, value] of Object.entries(worker.env)) {
          env[key] = template(value, vars);
          if (key !== "MMC_LOCAL_CONFIG_PATH" || backend !== "memcache") lines.push(poolEnvExport(key, value, vars));
        }
        if (usesStore && backend === "mooncake")
          lines.push('test -r "$MOONCAKE_CONFIG_PATH" || { echo "Cannot read $MOONCAKE_CONFIG_PATH" >&2; exit 1; }');
        const preflight_command = lines.join("\n");
        const launch_command = workerLaunchCommand(worker.argv, vars);
        const command = preflight_command + "\n" + launch_command;
        return { ...worker, env, serve_argv: worker.argv.map((x) => template(x, vars)),
          preflight_command, launch_command, command, argv: ["bash","-c",command] };
      });
      if (processes.length === 1) {
        const { command, argv, env } = processes[0];
        return { node_rank, host, processes, command, argv, env };
      }
      const argv = ["python3", "-c", supervisor, ...processes.map((i) => i.command)];
      return { node_rank, host, processes, argv, command: shellCommand(argv), env: {} };
    });
    const meta = poolRoleMeta(preset, role, pdNodes?.[role]?.rank);
    result[role] = { ...meta, ...node_commands[meta.currentNode], node_commands };
  }
  const pdLaunch = { ...layout, ...(poolMode && { pool_mode: poolMode, can_create_pool: canCreatePool }),
    backend: preset.select.kv_offload, preflight, inputs, steps };
  // A CDP callback and clients must use the same reachable interface.
  if (motor) {
    const bind = preset.coordinator?.bind ?? layout.proxy.bind
      ?? (protocols.has(layerwisePush) ? "$" + poolHostVariable(layout.proxy.host) : undefined);
    if (bind !== undefined) pdLaunch.proxy = { ...layout.proxy, bind };
  }
  const router = poolRouter(preset, pdLaunch, bindings, protocols, proxy, motor);
  if (poolMode === "existing") {
    delete pdLaunch.pool_config;
    delete pdLaunch.pool_service;
    if (layout.container) {
      const { host_prep, ...container } = layout.container;
      if (container.reuse_host_prep) container.host_prep = container.reuse_host_prep;
      pdLaunch.container = container;
    }
  }
  return { deployType: "pd_cluster", nodeCount: layout.hosts.length,
    pdRouter: motor ? "motor" : "ascend", orchestrator: motor ? "motor" : "ascend-proxy",
    frontendRequired: "python", kvConnector: { selected: selectedConnector, install: [], unavailableReason: null },
    pdLaunch, router, ...result };
}
