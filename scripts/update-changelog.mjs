/**
 * Record in changelog.json every upstream commit that touched a remote
 * source's recipes (models/ and overlays/ of its recipe directory), up to
 * the commit sources.lock.json pins, with the recipes it changed. Walks back
 * from the pinned commit until it reaches a recorded one, so the first run
 * backfills the whole history.
 *
 *   node scripts/update-changelog.mjs [--channel <name>]
 *
 * GITHUB_TOKEN is optional but a backfill needs it (one call per commit).
 */

import fs from "fs";
import path from "path";
import { ROOT, loadLock, loadSources, parseArgs } from "./lib/content-sources.mjs";
import { gh } from "./lib/github.mjs";

const FILE = path.join(ROOT, "changelog.json");
const RECIPE_FILE = /^(?:models|overlays)\/(.+)\.ya?ml$/;

const args = parseArgs(process.argv.slice(2));
const { defaultChannel, channels } = loadSources();
const channel = args.channel || process.env.RECIPES_CHANNEL || defaultChannel;
const lock = loadLock()[channel] || {};
const entries = fs.existsSync(FILE) ? JSON.parse(fs.readFileSync(FILE, "utf8")) : [];
const known = new Set(entries.map((e) => `${e.repo}@${e.sha}`));

// Commits that touched `dir` up to `head`, stopping at a recorded one.
async function newCommits(repo, dir, head) {
  const out = [];
  for (let page = 1; ; page++) {
    const batch = await gh(`/repos/${repo}/commits?sha=${head}&path=${encodeURIComponent(dir)}&per_page=100&page=${page}`);
    for (const c of batch) {
      if (known.has(`${repo}@${c.sha}`)) return out;
      out.push(c.sha);
    }
    if (batch.length < 100) return out;
  }
}

async function entry(repo, dir, sha) {
  const c = await gh(`/repos/${repo}/commits/${sha}`);
  const [, title, pr] = c.commit.message.split("\n")[0].match(/^(.*?)(?: \(#(\d+)\))?$/);
  const recipes = [];
  for (const f of c.files || []) {
    const id = path.posix.relative(dir, f.filename).match(RECIPE_FILE)?.[1];
    if (id && !recipes.some((r) => r.id === id)) recipes.push({ id, status: f.status });
  }
  return {
    date: c.commit.committer.date,
    repo,
    sha,
    title,
    pr: pr ? Number(pr) : null,
    author: c.author?.login || c.commit.author.name,
    recipes,
  };
}

for (const [name, spec] of Object.entries(channels[channel] || {})) {
  const pinned = lock[name];
  if (spec.local || !pinned) continue;
  const dirs = ["models", "overlays"].map((d) => path.posix.join(pinned.path, d));
  const shas = [...new Set((await Promise.all(dirs.map((d) => newCommits(pinned.repo, d, pinned.sha)))).flat())];
  for (let i = 0; i < shas.length; i += 10) {
    entries.push(...await Promise.all(shas.slice(i, i + 10).map((sha) => entry(pinned.repo, pinned.path, sha))));
  }
  console.log(`${name}: ${shas.length} new commit(s)`);
}

entries.sort((a, b) => b.date.localeCompare(a.date));
fs.writeFileSync(FILE, `[\n${entries.map((e) => JSON.stringify(e)).join(",\n")}\n]\n`);
