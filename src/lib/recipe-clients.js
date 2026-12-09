// Opt-in JSON clients shared by the interactive builder and both JSON/Markdown
// renderers. Recipes describe the payload and benchmark workload; the selected
// checkpoint and existing cluster endpoint controls own the target.

export const CLIENT_ENDPOINT_PATTERN = "^/(?!/)[A-Za-z0-9._~/-]*$";
export const CLIENT_RESERVED_BENCHMARK_ARG_PATTERN = "^(?:--(?:model|host|port|endpoint|backend|base[-_]url|dataset(?:[-_]name)?)(?:[=\\s]|$)|-m)";
const RESERVED_BENCHMARK_ARG_RE = new RegExp(CLIENT_RESERVED_BENCHMARK_ARG_PATTERN);

function singleEngineFlag(result, flag) {
  const argv = (result?.singleEnginePool ?? result?.single_engine_pool)?.serve_argv;
  const index = argv?.findLastIndex((arg) => arg === flag || arg.startsWith(flag + "=")) ?? -1;
  if (index >= 0) return argv[index] === flag ? argv[index + 1] : argv[index].slice(flag.length + 1);
}

/** Preserve the builder's existing client routing, including routerless KV. */
export function resolveClientTarget(result, endpoints = {}) {
  const deployType = result?.deployType ?? result?.deploy_type;
  const isPd = deployType === "pd_cluster";
  const hasKvRouter = deployType === "kv_store_lb" && !!result.router;
  const routed = isPd || hasKvRouter;
  const hostKey = routed ? "ROUTER_HOST" : deployType === "multi_node" ? "HEAD_IP" : "VLLM_HOST";
  const portKey = routed ? "ROUTER_PORT" : "VLLM_PORT";
  const defaultPort = result?.router?.port ?? singleEngineFlag(result, "--port") ?? (isPd ? 30000 : hasKvRouter ? 30080 : 8000);
  return {
    hostKey,
    portKey,
    host: String(endpoints[hostKey] || "localhost"),
    port: String(endpoints[portKey] || defaultPort),
  };
}

// Request data must stay literal, even when it contains $HEAD_IP or shell
// syntax. Unlike serve-command quoting, this never expands placeholders.
function shellQuote(value) {
  const str = String(value);
  return /^[A-Za-z0-9_./=:@,+%-]+$/.test(str)
    ? str
    : `'${str.replace(/'/g, "'\\''")}'`;
}

// A proxy bound to one interface must be contacted on that interface, even locally.
export function poolClients(recipe, result, poolInputs = {}) {
  const argv = result.prefill.instances[0].serve_argv;
  const servedName = argv.indexOf("--served-model-name");
  const client = recipe.client || { endpoint: "/v1/chat/completions",
    request_body: { messages: [{ role: "user", content: "Hello" }], max_tokens: 16 },
    benchmark: { backend: "openai-chat", dataset_name: "random" } };
  const bind = result.pdLaunch?.proxy.bind;
  const ref = bind && /^\$(?:\{(HOST_[A-Z0-9_]+)\}|(HOST_[A-Z0-9_]+))$/.exec(bind);
  const hostVariable = ref?.[1] || ref?.[2];
  const boundHost = hostVariable && (poolInputs["hosts." + hostVariable.slice(5).toLowerCase() + ".address"] || poolInputs[hostVariable]);
  const wildcard = !bind || bind === "0.0.0.0" || bind === "::";
  const host = wildcard ? poolInputs["hosts." + result.router.host + ".address"] || (bind === "::" ? "::1" : "localhost")
    : boundHost || bind;
  return renderJsonClient({ client, modelId: servedName < 0 ? argv[2] : argv[servedName + 1],
    host, port: String(result.router.port), hostVariable: boundHost ? undefined : hostVariable });
}

/** null preserves the legacy text and Omni paths for recipes without client. */
export function renderRecipeClients(recipe, variantKey, result, endpoints = {}) {
  const client = recipe.client;
  if (!client || (recipe.meta?.tasks || []).includes("omni")) return null;
  const target = resolveClientTarget(result, endpoints);
  const modelId = resolveClientModelId(recipe, variantKey, result);
  return renderJsonClient({ client, modelId, ...target });
}

export function resolveClientModelId(recipe, variantKey, result) {
  return singleEngineFlag(result, "--served-model-name") || recipe.variants?.[variantKey]?.model_id || recipe.model?.model_id || "model";
}

/** Format a declared client using the selected checkpoint and deployment target. */
export function renderJsonClient({ client, modelId, host, port, hostVariable }) {
  // Also enforce the selected-target invariants for programmatic callers.
  if (Object.prototype.hasOwnProperty.call(client.request_body, "model")) {
    throw new Error("client.request_body must not declare model; the selected variant supplies it");
  }
  const extraArgs = client.benchmark.args || [];
  if (extraArgs.some((arg) => RESERVED_BENCHMARK_ARG_RE.test(arg))) {
    throw new Error("client.benchmark.args must not override the selected model, target, endpoint, backend or dataset");
  }
  const body = JSON.stringify({ model: modelId, ...client.request_body }, null, 2);
  // Only a declared proxy host variable may expand. Bound addresses and request data stay literal.
  const variable = /^HOST_[A-Z0-9_]+$/.test(hostVariable ?? "") ? '"${' + hostVariable + '}"' : null;
  const urlHost = host.includes(":") && !host.startsWith("[") ? `[${host}]` : host;
  const url = variable ? "http://" + variable + shellQuote(`:${port}${client.endpoint}`) : shellQuote(`http://${urlHost}:${port}${client.endpoint}`);
  // Keep the join at runtime: Next 15's minifier folds a literal array into
  // a template whose backslash-newlines become JavaScript line continuations.
  const verifyLines = [
    `curl --fail-with-body -sS -X POST ${url}`,
    "  -H 'Content-Type: application/json'",
  ];
  verifyLines.push(`  --data-raw ${shellQuote(body)}`);
  const verifyCommand = verifyLines.join(" \\\n");
  const args = [
    ["--model", modelId],
    ["--host", host],
    ["--port", port],
    ["--backend", client.benchmark.backend],
    ["--dataset-name", client.benchmark.dataset_name],
    ["--endpoint", client.endpoint],
    ...(extraArgs.length ? [extraArgs] : []),
  ];
  const benchmarkCommand = ["vllm bench serve", ...args.map((parts) =>
    parts[0] === "--host" && variable ? "  --host " + variable : `  ${parts.map(shellQuote).join(" ")}`)].join(" \\\n");
  return {
    endpoint: client.endpoint,
    model_id: modelId,
    host,
    port,
    verify_command: verifyCommand,
    benchmark_command: benchmarkCommand,
  };
}
