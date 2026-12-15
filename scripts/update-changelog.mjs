/**
 * Record in changelog.json every upstream commit that touched a remote
 * source's recipes (models/ and overlays/ of its recipe directory), up to
 * the commit sources.lock.json pins, with the recipes it changed. Walks back
 * from the pinned commit until it reaches a recorded one, so the first run
 * backfills the whole history.
 *
 *   GITHUB_TOKEN=… node scripts/update-changelog.mjs [--channel <name>]
 *
 * Each GraphQL request lists up to 100 commits of every directory at once;
 * each new commit then costs one REST call per 300 files it changed.
 */

import fs from "fs";
import path from "path";
import { ROOT, loadLock, loadSources, parseArgs } from "./lib/content-sources.mjs";
import { gh, ghGraphql } from "./lib/github.mjs";

const FILE = path.join(ROOT, "changelog.json");
const RECIPE_FILE = /^(?:models|overlays)\/(.+)\.ya?ml$/;
const CONCURRENCY = 10;
const FILES_PER_PAGE = 300; // the most a commit's file list returns per page

const args = parseArgs(process.argv.slice(2));
const { defaultChannel, channels } = loadSources();
const channel = args.channel || process.env.RECIPES_CHANNEL || defaultChannel;
const lock = loadLock()[channel] || {};
const entries = fs.existsSync(FILE) ? JSON.parse(fs.readFileSync(FILE, "utf8")) : [];
const known = new Set(entries.map((e) => `${e.repo}@${e.sha}`));

// Fills each history's `shas` with the commits that touched its `dir` up to
// `head`, stopping at a recorded one. One request pages every unfinished history.
async function listNewCommits(histories) {
  let pending = histories;
  while (pending.length) {
    const data = await ghGraphql(`{${pending.map((h, i) => {
      const [owner, name] = h.repo.split("/").map((s) => JSON.stringify(s));
      const after = h.after ? `, after: ${JSON.stringify(h.after)}` : "";
      return `h${i}: repository(owner: ${owner}, name: ${name}) { object(oid: ${JSON.stringify(h.head)}) {
        ... on Commit { history(first: 100, path: ${JSON.stringify(h.dir)}${after}) {
          nodes { oid } pageInfo { hasNextPage endCursor } } } } }`;
    }).join("\n")}}`);
    pending = pending.filter((h, i) => {
      const history = data[`h${i}`]?.object?.history;
      if (!history) throw new Error(`${h.repo}@${h.head}: repository or commit not found`);
      const { nodes, pageInfo } = history;
      for (const { oid } of nodes) {
        if (known.has(`${h.repo}@${oid}`)) return false;
        h.shas.push(oid);
      }
      h.after = pageInfo.endCursor;
      return pageInfo.hasNextPage;
    });
  }
}

async function entry({ repo, path: dir }, sha) {
  const files = [];
  let c;
  for (let page = 1; ; page++) {
    c = await gh(`/repos/${repo}/commits/${sha}?per_page=${FILES_PER_PAGE}&page=${page}`);
    files.push(...(c.files || []));
    if ((c.files || []).length < FILES_PER_PAGE) break;
  }
  const [, title, pr] = c.commit.message.split("\n")[0].match(/^(.*?)(?: \(#(\d+)\))?$/);
  const recipes = [];
  for (const f of files) {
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

const sources = Object.entries(channels[channel] || {})
  .filter(([name, spec]) => !spec.local && lock[name])
  .map(([name]) => ({ name, ...lock[name] }));
const histories = sources.flatMap((s) => ["models", "overlays"].map((d) => ({
  source: s, repo: s.repo, head: s.sha, dir: path.posix.join(s.path, d), after: null, shas: [],
})));
await listNewCommits(histories);

for (const s of sources) {
  const shas = [...new Set(histories.filter((h) => h.source === s).flatMap((h) => h.shas))];
  for (let i = 0; i < shas.length; i += CONCURRENCY) {
    entries.push(...await Promise.all(shas.slice(i, i + CONCURRENCY).map((sha) => entry(s, sha))));
  }
  console.log(`${s.name}: ${shas.length} new commit(s)`);
}

entries.sort((a, b) => b.date.localeCompare(a.date));
fs.writeFileSync(FILE, `[\n${entries.map((e) => JSON.stringify(e)).join(",\n")}\n]\n`);
