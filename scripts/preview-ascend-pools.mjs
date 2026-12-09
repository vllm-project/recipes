// Exercise source-compatible example overlays through the normal site pipeline.
// The production channel and its source lock remain owned by the upstreams.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import yaml from "js-yaml";
import { ROOT, loadLock, loadSources } from "./lib/content-sources.mjs";

const mode = process.argv[2] || "dev";
if (!["dev", "build", "test", "site-api"].includes(mode)) throw new Error("Expected dev, build, test or site-api");
const { defaultChannel, channels } = loadSources();
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "recipes-ascend-pools-"));
// The deployed server also resolves selections from the default channel.
const channel = mode === "site-api" ? defaultChannel : mode === "test" ? path.basename(tmp) : "ascend-pool-examples";
const content = path.join(ROOT, ".content", channel);
const sources = {
  ...channels[defaultChannel],
  "pool-examples": {
    local: path.join(ROOT, "scripts/fixtures/ascend-pools"),
    role: "overlay",
    scope: { brands: ["Huawei"] },
  },
};
const env = {
  ...process.env,
  RECIPES_CHANNEL: channel,
  RECIPES_SOURCES: path.join(tmp, "sources.yaml"),
  ...(process.platform === "win32" && { CI: "1" }), // Windows developer machines may not allow symlinks.
  ...(mode === "test" ? { RECIPES_PUBLIC_DIR: path.join(tmp, "public"), CI: "1" } : {}),
};
try {
  fs.writeFileSync(env.RECIPES_SOURCES, yaml.dump({ default_channel: channel, channels: { [channel]: sources } }));
  fs.writeFileSync(path.join(tmp, "sources.lock.json"), JSON.stringify({ [channel]: loadLock()[defaultChannel] }));
  const steps = [
    ...(mode === "site-api" ? [] : [["scripts/sync-sources.mjs"]]),
    ["scripts/assemble-content.mjs", "--strict"],
    ["scripts/build-recipes-api.mjs"],
  ];
  if (mode === "test") {
    steps.push(["--test", ...fs.readdirSync(path.join(ROOT, "scripts"))
      .filter((file) => file.startsWith("test-ascend-pool") && file.endsWith(".mjs")).sort().map((file) => "scripts/" + file)]);
  } else if (mode !== "site-api") {
    steps.push([createRequire(import.meta.url).resolve("next/dist/bin/next"), mode, ...process.argv.slice(3)]);
  }
  for (const argv of steps) {
    const result = spawnSync(process.execPath, argv, { cwd: ROOT, stdio: "inherit", env });
    if (result.error) throw result.error;
    if (result.status !== 0) {
      process.exitCode = result.status || 1;
      break;
    }
    // Reuse the strict assembly in the API build and server.
    if (argv[0] === "scripts/assemble-content.mjs") env.RECIPES_CONTENT_DIR = content;
  }
} finally {
  if (mode === "test") fs.rmSync(content, { recursive: true, force: true });
  fs.rmSync(tmp, { recursive: true, force: true });
}
