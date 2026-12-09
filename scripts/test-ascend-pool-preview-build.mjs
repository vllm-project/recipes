import assert from "node:assert/strict";
import { test } from "node:test";
import { includesPoolExamples } from "./build-ascend-pool-preview.mjs";

const head = "a".repeat(40), base = "b".repeat(40), merge = "c".repeat(40);
const preview = { VERCEL_ENV: "preview", VERCEL_GIT_PROVIDER: "github", VERCEL_GIT_PULL_REQUEST_ID: "12", VERCEL_GIT_COMMIT_SHA: head };
const fixture = "scripts/fixtures/ascend-pools/overlays/example.yaml";

function repository(changed = "", refs = "") {
  const calls = [];
  return { calls, git: (args) => {
    calls.push(args);
    if (args[0] === "ls-remote") return refs;
    if (args[0] === "rev-list") return [merge, base, head].join(" ");
    if (args[0] === "diff") {
      assert.deepEqual(args.slice(3), [base, merge, "--", "scripts/fixtures/ascend-pools/"]);
      return changed;
    }
    return "";
  } };
}

test("local, production and non-GitHub builds use the pinned sources without a network request", () => {
  const repo = repository();
  for (const env of [{}, { ...preview, VERCEL_ENV: "production" }, { ...preview, VERCEL_GIT_PROVIDER: "gitlab" }]) {
    assert.equal(includesPoolExamples(env, repo.git), false);
  }
  assert.deepEqual(repo.calls, []);
});

test("only a fixture change in the exact Vercel PR checkout selects the examples", () => {
  assert.equal(includesPoolExamples(preview, repository().git), false);
  assert.equal(includesPoolExamples(preview, repository(fixture).git), true);
  assert.equal(includesPoolExamples({ ...preview, VERCEL_GIT_COMMIT_SHA: merge }, repository(fixture).git), true);
  const stale = repository(fixture);
  assert.equal(includesPoolExamples({ ...preview, VERCEL_GIT_COMMIT_SHA: base }, stale.git), false);
  assert.ok(!stale.calls.some(([command]) => command === "diff"));
});

test("fork previews can discover the PR by its head or merge SHA", () => {
  const refs = head + "\trefs/pull/12/head\n" + merge + "\trefs/pull/12/merge";
  for (const sha of [head, merge]) {
    const repo = repository(fixture, refs);
    assert.equal(includesPoolExamples({ ...preview, VERCEL_GIT_PULL_REQUEST_ID: "", VERCEL_GIT_COMMIT_SHA: sha }, repo.git), true);
    assert.equal(repo.calls.find(([command]) => command === "fetch").at(-1), "refs/pull/12/merge");
  }
  const duplicate = repository(fixture, refs + "\n" + head + "\trefs/pull/13/head");
  assert.equal(includesPoolExamples({ ...preview, VERCEL_GIT_PULL_REQUEST_ID: "" }, duplicate.git), false);
});

test("an unavailable GitHub merge ref falls back to the ordinary site build", () => {
  const unavailable = () => { throw new Error("merge ref missing"); };
  assert.equal(includesPoolExamples(preview, unavailable), false);
});
