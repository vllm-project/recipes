import assert from "node:assert/strict";
import { test } from "node:test";
import { copySelectionMarkdown, recipeAgentPrompt, selectionMarkdown, selectionUrls } from "../src/lib/recipe-markdown.js";
import { resolveSelection } from "../src/lib/recipe-render.js";
import { toBuilderRecipe } from "../src/lib/recipe-utils.js";
import { loadStrategies } from "../src/lib/strategies.js";
import { loadTaxonomy } from "../src/lib/taxonomy.js";
import { poolRecipe } from "./fixtures/ascend-pool.mjs";

const strategies = loadStrategies();
const taxonomy = loadTaxonomy();

for (const preset of ["pd", "mooncake"]) test(`Copy page includes the guide and local inputs for ${preset}`, async (t) => {
  const recipe = poolRecipe();
  recipe.guide = "## Deployment notes\n\nSee the complete model guide.";
  const builderRecipe = toBuilderRecipe(recipe);
  assert.equal(builderRecipe.guide, undefined);
  const getRecipe = t.mock.method(globalThis, "fetch", async () => Response.json({
    guide: recipe.guide, meta: { description: "Superseded model data" },
  }));
  const hardware = recipe.presets[preset].hardware;
  const query = new URLSearchParams({ preset, hardware });
  const urls = selectionUrls("https://recipes.example", recipe.hf_id, query, hardware);
  const options = { strategies, taxonomy, urls };

  const resolve = (source, poolInputs) => resolveSelection(source, query, strategies, taxonomy, { poolInputs });
  const path = "/site/pool/config";
  const poolInputs = preset === "pd"
    ? { "hosts.pd0.address": "192.0.2.17", "hosts.pd0.MEMCACHE_CONFIG_DIR": path }
    : { MOONCAKE_CONFIG_PATH: path };
  const resolved = resolve(recipe);
  const published = selectionMarkdown(recipe, resolved, options);
  const { rendering } = resolved;
  const prompt = recipeAgentPrompt({ hfId: recipe.hf_id, markdownUrl: urls.md, pooled: !!(rendering.pd_launch || rendering.single_engine_pool) });
  assert.ok(prompt.split("\n").includes(urls.md));
  assert.match(prompt, /"Serve" in order, using the host or container specified for each step/);
  assert.doesNotMatch(prompt, /proxy/i);
  assert.equal(await copySelectionMarkdown(builderRecipe, resolve(builderRecipe), options), published);
  const local = await copySelectionMarkdown(builderRecipe, resolve(builderRecipe, poolInputs), options);
  assert.equal(local, selectionMarkdown(recipe, resolve(recipe, poolInputs), options));
  assert.match(local, /\n## Guide\n/);
  assert.match(local, /\n### Deployment notes\n/);
  assert.ok(local.includes(path));
  if (preset === "pd") assert.ok(local.includes("192.0.2.17"));
  assert.ok(!published.includes(path));
  assert.deepEqual(getRecipe.mock.calls.map(({ arguments: args }) => args), [
    ["/test/Ascend-PD.json"], ["/test/Ascend-PD.json"],
  ]);
});

test("Copy page reports a failed guide request instead of copying a truncated page", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 503 }));
  await assert.rejects(copySelectionMarkdown(toBuilderRecipe(poolRecipe())), /HTTP 503/);
});
