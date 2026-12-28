import assert from "node:assert/strict";
import test from "node:test";
import { resolveClientCommands } from "../src/lib/client-commands.js";
import { resolveCommand, resolveOmniCommand } from "../src/lib/command-synthesis.js";
import { resolveOmniTasks } from "../src/lib/omni-tasks.js";
import { clientUrl } from "../src/lib/recipe-clients.js";

const client = { host: "serve.example", port: "8123" };

function requestBody(command) {
  const data = command.match(/  (?:-d|--data-raw) '([\s\S]*)'$/);
  assert.ok(data, "expected a quoted JSON request body");
  return JSON.parse(data[1].replaceAll("'\\''", "'"));
}

test("the Qwen VL reranker gets a rerank request and benchmark", () => {
  const modelId = "Qwen/Qwen3-VL-Reranker-2B";
  const { verifyCmd, benchCmd } = resolveClientCommands({
    ...client,
    modelId,
    tasks: ["embedding", "multimodal"],
    argv: ["vllm", "serve", modelId, "--runner", "pooling",
      "--chat-template", "/vllm-workspace/vllm/examples/pooling/score/template/qwen3_vl_reranker.jinja"],
  });

  assert.match(verifyCmd, /^curl http:\/\/serve\.example:8123\/v1\/rerank /);
  const body = requestBody(verifyCmd);
  assert.equal(body.model, modelId);
  assert.equal(typeof body.query, "string");
  assert.equal(body.documents.length, 2);
  assert.match(benchCmd, /--backend vllm-rerank/);
  assert.match(benchCmd, /--endpoint \/v1\/rerank/);
  assert.match(benchCmd, /--dataset-name random-rerank/);
  assert.match(benchCmd, /--host serve\.example/);
  assert.match(benchCmd, /--port 8123/);
  assert.doesNotMatch(benchCmd, /--random-output-len/);
});

test("an embedding variant gets an embeddings request and benchmark", () => {
  const modelId = "jinaai/jina-embeddings-v5-text-small-retrieval";
  const { verifyCmd, benchCmd } = resolveClientCommands({
    ...client,
    modelId,
    tasks: ["embedding"],
  });

  assert.match(verifyCmd, /\/v1\/embeddings/);
  assert.deepEqual(requestBody(verifyCmd), { model: modelId, input: "Hello" });
  assert.match(benchCmd, /--backend openai-embeddings/);
  assert.match(benchCmd, /--endpoint \/v1\/embeddings/);
  assert.doesNotMatch(benchCmd, /--random-output-len/);
});

test("the selected serving arguments can specify a pooling task", () => {
  for (const argv of [
    ["--runner", "pooling", "--pooler-config", '{"task":"embed"}'],
    ["--runner=pooling", "--pooler-config.task=embed"],
    ["--convert=embed"],
  ]) {
    const { verifyCmd } = resolveClientCommands({ ...client, modelId: "org/custom-model", argv });
    assert.match(verifyCmd, /\/v1\/embeddings/);
  }
});

test("pooling tasks without a supported example do not get chat commands", () => {
  for (const [modelId, argv] of [
    ["org/classifier", ["--runner", "pooling"]],
    ["org/embedding-model", ["--runner", "pooling", "--pooler-config.task", "classify"]],
  ]) {
    assert.deepEqual(resolveClientCommands({ ...client, modelId, tasks: ["embedding"], argv }),
      { verifyCmd: null, benchCmd: null });
  }
});

test("generation recipes keep the chat example and generation benchmark", () => {
  const modelId = "Qwen/Qwen3-0.6B";
  const { verifyCmd, benchCmd } = resolveClientCommands({ ...client, modelId, tasks: ["text"] });
  assert.match(verifyCmd, /\/v1\/chat\/completions/);
  assert.deepEqual(requestBody(verifyCmd), {
    model: modelId,
    messages: [{ role: "user", content: "Hello" }],
    max_tokens: 32,
  });
  assert.match(benchCmd, /--dataset-name random /);
  assert.match(benchCmd, /--random-output-len 1024/);
  assert.doesNotMatch(benchCmd, /--served-model-name/);
});

test("generated requests follow the selected hardware's first served name", () => {
  const modelId = "org/checkpoint";
  const recipe = {
    model: { model_id: modelId, base_args: ["--served-model-name", "base"] },
    variants: { default: { hardware_overrides: {
      h200: { extra_args: ["--served-model-name", "primary", "secondary"] },
    } } },
  };
  for (const [hw, alias] of [["h100", "base"], ["h200", "primary"]]) {
    const { argv } = resolveCommand(recipe, "default", "single_node_tp", hw, [],
      { single_node_tp: {} }, { hardware_profiles: { h100: {}, h200: {} } });
    const { verifyCmd, benchCmd } = resolveClientCommands({ ...client, modelId, argv });
    assert.equal(requestBody(verifyCmd).model, alias);
    assert.ok(benchCmd.includes(`--served-model-name ${alias} `));
    assert.match(benchCmd, /--model org\/checkpoint /);
  }
});

test("pooling keeps its checkpoint-specific endpoint when the alias is opaque", () => {
  for (const [modelId, endpoint] of [["org/text-embeddings", "embeddings"], ["org/text-reranker", "rerank"]]) {
    const { verifyCmd, benchCmd } = resolveClientCommands({
      ...client, modelId, tasks: ["embedding"], argv: ["--served-model-name", "old", "--served-model-name=live"],
    });
    assert.ok(verifyCmd.includes(`/v1/${endpoint} `));
    assert.equal(requestBody(verifyCmd).model, "live");
    assert.ok(benchCmd.includes(`--model ${modelId} `));
    assert.match(benchCmd, /--served-model-name live /);
  }
});

test("a PD prefill alias is used when the decode command omits it", () => {
  const { verifyCmd, benchCmd } = resolveClientCommands({
    ...client, modelId: "org/checkpoint", argv: ["--port", "8002"], prefillArgv: ["--served-model-name", "live"],
  });
  assert.equal(requestBody(verifyCmd).model, "live");
  assert.match(benchCmd, /--served-model-name live /);
});

test("Omni examples follow the active task checkpoint and served name", () => {
  const recipe = { model: { model_id: "org/base" }, omni: { tasks: [{ id: "i2i", model_id: "org/image" }] } };
  const [task] = resolveOmniTasks(recipe);
  for (const alias of [null, "image-api"]) {
    const omniTask = { ...task, extraArgs: alias ? ["--served-model-name", alias] : [] };
    const { modelId, argv } = resolveOmniCommand(recipe, "default", omniTask, {});
    const { verifyCmd, benchCmd } = resolveClientCommands({ ...client, modelId, argv, omniTask });
    assert.equal(requestBody(verifyCmd).model, alias || "org/image");
    assert.match(benchCmd, /--model org\/image /);
    assert.equal(benchCmd.includes("--served-model-name image-api"), !!alias);
  }
});

const declaredClient = {
  endpoint: "/v2/custom-score",
  request_body: {
    query: "<Instruct>: Retrieve relevant passages.\n<Query>: What is the capital of China?\n",
    documents: ["<Document>: It's Beijing. Literal $HEAD_IP.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"],
  },
  benchmark: {
    backend: "vllm-rerank",
    dataset_name: "random-rerank",
    args: ["--random-input-len", "200", "--num-prompts", "17"],
  },
};

test("cURL brackets IPv6 addresses once and Bench keeps the original host", () => {
  const [image, video] = resolveOmniTasks({ omni: { tasks: ["t2i", "t2v"] } });
  for (const [options, endpoint] of [
    [{}, "/v1/chat/completions"],
    [{ argv: ["--convert=embed"] }, "/v1/embeddings"],
    [{ tasks: ["embedding"], modelId: "org/reranker" }, "/v1/rerank"],
    [{ client: declaredClient }, declaredClient.endpoint],
    [{ omniTask: image }, "/v1/images/generations"],
    [{ omniTask: video }, "/v1/videos/sync"],
  ]) {
    const { verifyCmd, benchCmd } = resolveClientCommands({
      ...client, modelId: "org/model", host: "2001:db8::1", ...options,
    });
    assert.ok(verifyCmd.includes(`'http://[2001:db8::1]:8123${endpoint}'`), verifyCmd);
    assert.match(benchCmd, /--host 2001:db8::1 /);
  }
  for (const host of ["[::1]", "127.0.0.1", "localhost"]) {
    const { verifyCmd } = resolveClientCommands({ ...client, modelId: "org/model", host });
    assert.ok(verifyCmd.includes(`http://${host}:8123/v1/chat/completions`), verifyCmd);
  }
});

test("cURL and Bench use the same host for missing or non-string inputs", () => {
  for (const [host, expected] of [
    [undefined, "localhost"], [null, "localhost"], ["", "localhost"], [1234, "1234"],
  ]) {
    assert.equal(clientUrl(host, 8123, "/test"), `http://${expected}:8123/test`);
    for (const client of [undefined, declaredClient]) {
      const { verifyCmd, benchCmd } = resolveClientCommands({
        modelId: "org/model", host, port: "8123", client,
      });
      assert.ok(verifyCmd.includes(`http://${expected}:8123/`), verifyCmd);
      assert.ok(benchCmd.includes(`--host ${expected} `), benchCmd);
    }
  }
});

test("generated cURL examples preserve shell references in the target", () => {
  const { verifyCmd } = resolveClientCommands({
    modelId: "org/model", host: "$HEAD_IP", port: "${VLLM_PORT}",
  });
  assert.ok(verifyCmd.includes('"$HEAD_IP"'));
  assert.ok(verifyCmd.includes('"${VLLM_PORT}"'));
});

test("a declared client overrides recognized pooling examples with the selected model and target", () => {
  for (const [modelId, host, port, argv] of [
    ["Qwen/Qwen3-Reranker-0.6B", "router.example", "31000", ["--runner", "pooling"]],
    ["org/alternate-embedding-model", "head.example", "9002", ["--convert=embed"]],
  ]) {
    const commands = resolveClientCommands({
      modelId, host, port, argv, tasks: ["embedding"], client: declaredClient,
    });
    assert.deepEqual(Object.keys(commands).sort(), ["benchCmd", "verifyCmd"]);
    assert.ok(commands.verifyCmd.includes("http://" + host + ":" + port + declaredClient.endpoint));
    assert.match(commands.verifyCmd, /^curl --fail-with-body -sS -X POST /);
    assert.deepEqual(requestBody(commands.verifyCmd), { model: modelId, ...declaredClient.request_body });
    assert.ok(commands.benchCmd.includes("--model " + modelId));
    assert.ok(commands.benchCmd.includes("--host " + host));
    assert.ok(commands.benchCmd.includes("--port " + port));
    assert.match(commands.benchCmd, /--endpoint \/v2\/custom-score/);
    assert.match(commands.benchCmd, /--backend vllm-rerank/);
    assert.match(commands.benchCmd, /--dataset-name random-rerank/);
    assert.match(commands.benchCmd, /--random-input-len 200/);
    assert.match(commands.benchCmd, /--num-prompts 17/);
    assert.doesNotMatch(commands.benchCmd, /--random-output-len/);
  }
});

test("a declared custom endpoint is available when the pooling heuristic has no example", () => {
  const selection = {
    ...client, modelId: "org/custom-pooling-checkpoint", tasks: ["embedding"],
    argv: ["--runner=pooling", "--pooler-config.task=classify"],
  };
  assert.deepEqual(resolveClientCommands(selection), { verifyCmd: null, benchCmd: null });
  const commands = resolveClientCommands({ ...selection, client: declaredClient });
  assert.deepEqual(requestBody(commands.verifyCmd), { model: selection.modelId, ...declaredClient.request_body });
  assert.ok(commands.verifyCmd.includes("http://serve.example:8123/v2/custom-score"));
  assert.match(commands.benchCmd, /--endpoint \/v2\/custom-score/);
  assert.doesNotMatch(commands.verifyCmd, /\/v1\/chat\/completions/);
});

test("invalid client declarations do not silently fall back to inferred examples", () => {
  const selection = { ...client, modelId: "org/embedding-model", tasks: ["embedding"] };
  const wrongModel = structuredClone(declaredClient);
  wrongModel.request_body.model = "org/wrong-model";
  assert.throws(() => resolveClientCommands({ ...selection, client: wrongModel }), /must not declare model/);
  const wrongTarget = structuredClone(declaredClient);
  wrongTarget.benchmark.args.push("--host=wrong.example");
  assert.throws(() => resolveClientCommands({ ...selection, client: wrongTarget }), /must not override/);
});

test("an explicit generate runner overrides the embedding category unless a client is declared", () => {
  const selection = {
    ...client, modelId: "org/embedding-model", tasks: ["embedding"], argv: ["--runner=generate"],
  };
  const inferred = resolveClientCommands(selection);
  assert.match(inferred.verifyCmd, /\/v1\/chat\/completions/);
  assert.match(inferred.benchCmd, /--random-output-len 1024/);
  const declared = resolveClientCommands({ ...selection, client: declaredClient });
  assert.match(declared.verifyCmd, /\/v2\/custom-score/);
  assert.deepEqual(requestBody(declared.verifyCmd), { model: selection.modelId, ...declaredClient.request_body });
});

test("the last repeated serving option determines the inferred client", () => {
  for (const [argv, endpoint] of [
    [["--runner", "pooling", "--runner=generate"], "/v1/chat/completions"],
    [["--runner=generate", "--runner", "pooling"], "/v1/embeddings"],
    [["--runner=pooling", "--pooler-config.task", "embed", "--pooler-config.task=score"], "/v1/rerank"],
    [["--runner=pooling", "--pooler-config.task=score", "--pooler-config.task", "embed"], "/v1/embeddings"],
  ]) {
    const commands = resolveClientCommands({ ...client, modelId: "org/embedding-model", tasks: ["embedding"], argv });
    assert.ok(commands.verifyCmd.includes("http://serve.example:8123" + endpoint), argv.join(" "));
  }
});

test("a reasoning parser raises the example's token budget", () => {
  const modelId = "Qwen/Qwen3-4B";
  const parser = ["--reasoning-parser", "qwen3"];
  for (const [options, expected] of [
    [{ argv: parser }, 1024],
    [{ argv: ["--reasoning-parser=qwen3"] }, 1024],
    [{ argv: ["--dyn-reasoning-parser", "basic"] }, 1024],
    [{ argv: [], gatewayArgv: parser }, 1024],
    [{ argv: [], prefillArgv: parser }, 1024],
    [{ argv: ["--tool-call-parser", "hermes"] }, 32],
  ]) {
    const { verifyCmd } = resolveClientCommands({ ...client, modelId, tasks: ["text"], ...options });
    assert.equal(requestBody(verifyCmd).max_tokens, expected);
  }
});
