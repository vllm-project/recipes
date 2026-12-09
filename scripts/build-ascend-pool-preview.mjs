import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repository = "https://github.com/vllm-project/recipes.git";
const examples = "scripts/fixtures/ascend-pools/";

function runGit(args, cwd) {
  return execFileSync("git", args, { cwd, encoding: "utf8", timeout: 30000, stdio: ["ignore", "pipe", "pipe"] }).trim();
}

// GitHub's PR merge ref has the base and contributor commits as its parents.
// Compare trees at the deployed revision, without relying on a local base
// branch, credentials, or the shared GitHub API rate limit.
export function includesPoolExamples(env, git = runGit) {
  const sha = env.VERCEL_GIT_COMMIT_SHA;
  if (env.VERCEL_ENV !== "preview" || env.VERCEL_GIT_PROVIDER !== "github" || !/^[a-f\d]{40}$/i.test(sha || "")) return false;
  let tmp;
  try {
    let number = env.VERCEL_GIT_PULL_REQUEST_ID;
    if (!/^[1-9]\d*$/.test(number || "")) {
      // On a fork deployment the PR number and branch owner can be missing.
      // The SHA still identifies its upstream PR, even for a synthetic branch.
      const refs = git(["ls-remote", repository, "refs/pull/*/head", "refs/pull/*/merge"]);
      const matching = new Set([...refs.matchAll(/^([a-f\d]{40})\s+refs\/pull\/(\d+)\/(?:head|merge)$/gm)]
        .filter((match) => match[1] === sha).map((match) => match[2]));
      if (matching.size !== 1) return false;
      [number] = matching;
    }
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-preview-git-"));
    git(["init", "--bare", "--quiet"], tmp);
    git(["fetch", "--quiet", "--no-tags", "--depth=2", "--filter=blob:none", repository, "refs/pull/" + number + "/merge"], tmp);
    const [merge, base, head] = git(["rev-list", "--parents", "-1", "FETCH_HEAD"], tmp).split(" ");
    if (!base || !head || (sha !== head && sha !== merge)) return false;
    return Boolean(git(["diff", "--no-renames", "--name-only", base, merge, "--", examples], tmp));
  } catch {
    console.warn("[recipes] Could not compare the PR's fixture tree; building the pinned sources.");
    return false;
  } finally {
    if (tmp) fs.rmSync(tmp, { recursive: true, force: true });
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  if (includesPoolExamples(process.env)) {
    console.log("[recipes] Including this PR's Ascend pool examples in the preview.");
    const result = spawnSync(process.execPath, ["scripts/preview-ascend-pools.mjs", "site-api"], { stdio: "inherit" });
    if (result.error) throw result.error;
    process.exitCode = result.status ?? 1;
  } else {
    await import("./build-recipes-api.mjs");
  }
}
