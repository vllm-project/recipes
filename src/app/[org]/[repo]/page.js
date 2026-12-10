import { Suspense } from "react";
import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { checkpointVariantKey, getAllRecipes, getAllRoutablePairs, findVariantRedirect, getRecipeByHfId } from "@/lib/recipes";
import { omniOutputs, recipeHref, resolveRelatedRecipes, toBuilderRecipe } from "@/lib/recipe-utils";
import { siteUrl } from "@/lib/site-url";
import { changeUrl, recipeChanges } from "@/lib/changelog";
import { loadStrategies } from "@/lib/strategies";
import { loadTaxonomy } from "@/lib/taxonomy";
import { resolveRecipePlatforms } from "@/lib/platforms";
import { getProviderLogo, getProviderLogoClass } from "@/lib/providers";
import { CommandBuilder } from "@/components/recipes/CommandBuilder";
import { CommandFallback } from "@/components/recipes/CommandFallback";
import { CopyPage } from "@/components/recipes/CopyPage";
import { resolveSelection } from "@/lib/recipe-render";
import { presetVariantKey, vllmVersionLink } from "@/lib/command-synthesis";
import { GuideLinks } from "@/components/recipes/GuideLinks";
import { ReferenceTabs } from "@/components/recipes/ConfigSections";
import { whenLabels } from "@/lib/recipe-context";
import { presetLinkQuery } from "@/lib/selection-params";
import { DeployDialog } from "@/components/recipes/DeployDialog";
import { HuggingFaceIcon } from "@/components/icons/PlatformLogos";
import { OmniMark } from "@/components/icons/OmniMark";
import { TASK_ICON, TASK_LABEL, OUTPUT_ICON, OUTPUT_LABEL } from "@/components/recipes/task-icons";
import ShellCode from "@/components/recipes/ShellCode";
import { SHELL_LANGS } from "@/lib/shell-highlight";
import Markdown from "react-markdown";
import { guideRehypePluginsFor, guideRemarkPlugins } from "@/lib/guide-markdown";
import { Badge } from "@/components/ui/badge";
import { Cpu, Layers, Pencil, Bug, ExternalLink, Link2, Info } from "lucide-react";
import { brandsLabel, recipeCoverage, recipeDerivation } from "@/lib/recipe-coverage";
import {
  buildBreadcrumbLd,
  buildSoftwareApplicationLd,
  buildTechArticleLd,
  hardwareLabel,
  jsonLdScript,
} from "@/lib/jsonld";

export async function generateStaticParams() {
  return getAllRoutablePairs();
}

export async function generateMetadata({ params }) {
  const { org, repo } = await params;
  const recipe = getRecipeByHfId(org, repo);
  if (!recipe) return {};
  const { meta, model } = recipe;
  // Page <title> uses the canonical hf_id (e.g. "deepseek-ai/DeepSeek-V3.2")
  // — that's what people search for. The layout template appends " | vLLM
  // Recipes" so the final tab reads "deepseek-ai/DeepSeek-V3.2 | vLLM Recipes".
  const title = `${org}/${repo}`;
  const paramStr = model.parameter_count
    ? model.active_parameters && model.active_parameters !== model.parameter_count
      ? `${model.parameter_count} / ${model.active_parameters} active`
      : model.parameter_count
    : "";
  const ctxStr = model.context_length ? `${(model.context_length / 1024).toFixed(0)}K ctx` : "";
  const metaLine = [paramStr, (model.architecture || "").toUpperCase(), ctxStr]
    .filter(Boolean)
    .join(" · ");
  const versionStr = model.min_vllm_version ? `vLLM ${model.min_vllm_version}+` : "";
  // og:title follows the umbrella spec (PROD-5):
  //   "<Model Name> on vLLM — Serve command for <hardware list>"
  // The og:site_name already provides "vLLM Recipes" branding, so the on-vLLM
  // suffix here is purely a SERP-snippet signal. Falls back to the model meta
  // line when no verified hardware is listed.
  const hwList = hardwareLabel(recipe);
  const ogTitle = hwList
    ? `${repo} on vLLM — Serve command for ${hwList}`
    : metaLine
    ? `${title} — ${metaLine}`
    : title;
  // <meta name="description"> follows the umbrella spec template too. Prefer
  // the recipe's own description, then fall back to the templated form.
  const templateDescription = `Recommended vllm serve command, hardware matrix, and flag explanations for serving ${recipe.hf_id} with vLLM${hwList ? ` on ${hwList}` : ""}.`;
  const description = meta.description || templateDescription;
  const ogUrl = `/og?title=${encodeURIComponent(title)}&meta=${encodeURIComponent(
    metaLine
  )}&version=${encodeURIComponent(versionStr)}&path=${encodeURIComponent(`/${org}/${repo}`)}`;
  return {
    title,
    description,
    openGraph: {
      type: "article",
      title: ogTitle,
      description,
      url: `/${org}/${repo}`,
      images: [{ url: ogUrl, width: 1200, height: 630, alt: title }],
    },
    twitter: {
      card: "summary_large_image",
      title: ogTitle,
      description,
      images: [ogUrl],
    },
    alternates: {
      canonical: `/${org}/${repo}`,
      // Agent-readable forms: the selected configuration as Markdown (same
      // query string as the page), and the static JSON API.
      types: {
        "text/markdown": `/${recipe.hf_id}.md`,
        "application/json": `/${recipe.hf_id}.json`,
      },
    },
  };
}

// The header's task badges, matching the cards: most specific first, "text"
// dropped when the model is more than a text model (VLM YAMLs list it either
// way, in either order), and an omni recipe showing what it generates, since
// the vLLM-Omni badge beside it already says how it is served.
const HEADER_KIND_ORDER = ["omni", "embedding", "multimodal", "text"];
function recipeHeaderKinds(recipe) {
  const tasks = recipe.meta.tasks || [];
  const kinds = HEADER_KIND_ORDER.filter((t) => tasks.includes(t));
  const shown = kinds.length > 1 ? kinds.filter((t) => t !== "text") : kinds;
  return shown.flatMap((t) => {
    if (t === "omni") {
      const outputs = omniOutputs(recipe);
      if (outputs.length) {
        return outputs.map((o) => ({ key: `omni-${o}`, label: OUTPUT_LABEL[o], Icon: OUTPUT_ICON[o] }));
      }
    }
    return [{ key: t, label: TASK_LABEL[t] || t, Icon: t === "omni" ? null : TASK_ICON[t] }];
  });
}

export default async function RecipePage({ params, searchParams }) {
  const { org, repo } = await params;
  const recipe = getRecipeByHfId(org, repo);
  if (!recipe) {
    const v = findVariantRedirect(org, repo);
    if (v?.parent.meta.supported_variants) {
      // Keep both the checkpoint identity (even "default") and the hardware
      // the reader requested. Dropping either can select a sibling variant.
      const query = new URLSearchParams(await searchParams);
      const modelId = v.parent.variants[v.variantKey].model_id;
      const key = checkpointVariantKey(v.parent, modelId, query, loadTaxonomy().hardware_profiles);
      if (!key) return (
        <main className="py-6 space-y-3">
          <p role="alert">Variant “{query.get("variant")}” does not identify checkpoint {modelId}.</p>
          <Link className="underline" href={`/${modelId}`}>Open {modelId}</Link>
        </main>
      );
      query.set("variant", key);
      redirect(`/${v.parent.hf_id}?${query}`);
    }
    // `?variant=default` is redundant — the builder already opens on the
    // default variant, so a default-variant checkpoint lands on a clean URL.
    if (v) {
      const qs = v.variantKey === "default" ? "" : `?variant=${encodeURIComponent(v.variantKey)}`;
      redirect(`/${v.parent.hf_org}/${v.parent.hf_repo}${qs}`);
    }
    notFound();
  }
  if (org !== recipe.hf_org || repo !== recipe.hf_repo) {
    const qs = new URLSearchParams(await searchParams).toString();
    redirect(`/${recipe.hf_org}/${recipe.hf_repo}${qs ? `?${qs}` : ""}`);
  }

  const versionLink = vllmVersionLink(recipe.model);
  const headerKinds = recipeHeaderKinds(recipe);
  const strategies = loadStrategies();
  const taxonomy = loadTaxonomy();
  const guide = recipe.guide || "";
  // The builder (notes under the command) and the reference tabs below it
  // (ConfigSections) filter these on its selection; the
  // Markdown is rendered here, on the server, and handed over as nodes.
  const hardwareSlim = Object.fromEntries(Object.entries(taxonomy.hardware_profiles || {}).map(
    ([id, h]) => [id, { display_name: h.display_name, generation: h.generation, brand: h.brand, compute_arch: h.compute_arch }]
  ));
  const strategyLabels = Object.fromEntries(Object.entries(strategies).map(([id, s]) => [id, s.display_name || id]));
  const presets = Object.entries(recipe.presets || {}).map(([key, p]) => ({
    key, label: p.label, hardware: p.hardware, strategy: p.strategy || null, workload: p.workload || null,
    description: p.description || null, default: !!p.default, source: p.source || null,
    variants: (p.variants || []).map((v) => recipe.variants?.[v]?.label || recipe.variants?.[v]?.precision?.toUpperCase() || v),
    // The no-JS / new-tab "Use this preset" link, from the full preset.
    linkQuery: recipe.meta.supported_variants?.[p.hardware]
      && !presetVariantKey(recipe, p, taxonomy.hardware_profiles[p.hardware], p.hardware)
      ? null : presetLinkQuery(key, p),
    points: Object.entries(p.points || {}).map(([k, pt]) => ({ key: k, label: pt.label, concurrency: pt.concurrency ?? null })),
    image: typeof p.image === "string" ? { vllm: p.image } : (p.image || null),
    runbook: p.runbook ? <GuideMarkdown prefix={`preset-${key}-`}>{p.runbook}</GuideMarkdown> : null,
    toc: p.runbook ? markdownToc(p.runbook, `preset-${key}-`) : [],
  }));
  const whenCtx = { hardwareProfiles: taxonomy.hardware_profiles || {}, strategies, recipe };
  const notes = (recipe.notes || []).map((n) => ({
    title: n.title || null, when: n.when || null, body: <GuideMarkdown>{n.body}</GuideMarkdown>,
  }));
  const issueIds = new Map();
  const troubleshooting = (recipe.troubleshooting || []).map((t) => {
    const base = `issue-${slugify(t.title)}`;
    const n = issueIds.get(base) || 0;
    issueIds.set(base, n + 1);
    return {
      id: n ? `${base}-${n}` : base, title: t.title, when: t.when || null, labels: whenLabels(t.when, whenCtx),
      body: <GuideMarkdown prefix={`${n ? `${base}-${n}` : base}-`}>{t.body}</GuideMarkdown>,
    };
  });
  const sectionProps = { hfId: recipe.hf_id, hardware: hardwareSlim, strategyLabels, presets, troubleshooting };
  const copyPageLabels = {
    hardware: Object.fromEntries(Object.entries(hardwareSlim).map(([id, h]) => [id, h.display_name || id])),
    strategies: strategyLabels,
    variants: Object.fromEntries(Object.entries(recipe.variants || {}).map(([k, v]) => [k, v.label || v.precision?.toUpperCase() || k])),
  };
  // What the builder opens on with no query, for the static HTML.
  const fallback = resolveSelection(recipe, new URLSearchParams(), strategies, taxonomy);
  const fallbackHw = taxonomy.hardware_profiles?.[fallback.selection.hardware] || {};
  const fallbackVariant = recipe.variants?.[fallback.selection.variant] || {};
  const fallbackSummary = [
    `${fallbackHw.gpu_count ? `${fallbackHw.gpu_count}× ` : ""}${fallbackHw.display_name || fallback.selection.hardware}`,
    !fallback.omni && (strategies[fallback.selection.strategy]?.display_name || fallback.selection.strategy),
    fallbackVariant.label || fallbackVariant.precision?.toUpperCase(),
  ].filter(Boolean).join(" · ");
  const logo = getProviderLogo(recipe.hf_org);

  // Per-recipe platform opt-in. Each entry is either a bare id ("modal") or
  // an object with overrides ({ id: "modal", install, url, blurb }) for
  // recipes that ship their own deploy script.
  const enabledPlatforms = resolveRecipePlatforms(recipe.meta?.platforms);

  const allRecipes = getAllRecipes();
  // related_recipes can be either "org/repo" HF id or the old slug format;
  // the id match is case-insensitive (the HF org is lowercase, the directory
  // name that derives hf_id is not).
  const related = resolveRelatedRecipes(recipe, allRecipes);
  const changes = recipeChanges(recipe.hf_id);
  const coverage = recipeCoverage(recipe, taxonomy);
  const derivation = recipeDerivation(recipe);

  // JSON-LD @graph: TechArticle is the spec'd primary type (PROD-8), but
  // SoftwareApplication carries useful schema (softwareRequirements, sameAs
  // to HuggingFace) Google honours separately, so we keep both alongside the
  // BreadcrumbList that mirrors the URL hierarchy.
  const jsonLd = {
    "@context": "https://schema.org",
    "@graph": [
      buildTechArticleLd(recipe),
      buildSoftwareApplicationLd(recipe),
      buildBreadcrumbLd([
        { name: "vLLM Recipes", url: "/" },
        { name: recipe.meta.provider, url: `/${recipe.hf_org}` },
        { name: recipe.hf_repo, url: `/${recipe.hf_org}/${recipe.hf_repo}` },
      ]),
    ],
  };

  return (
    <main className="py-6 w-full min-w-0">
      <script
        type="application/ld+json"
        // eslint-disable-next-line react/no-danger
        dangerouslySetInnerHTML={jsonLdScript(jsonLd)}
      />
      {/* ── Model header ── */}
      <header className="mb-8">
        <div className="flex items-start gap-4 mb-4">
          {logo && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={logo} alt={recipe.meta.provider} width={44} height={44} className={`rounded-xl mt-0.5 shrink-0 ${getProviderLogoClass(recipe.hf_org)}`} />
          )}
          <div className="min-w-0 flex-1">
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight font-mono break-all">
              <span className="text-muted-foreground font-normal">{recipe.hf_org}/</span>
              {recipe.hf_repo}
            </h1>
            <p className="text-sm text-muted-foreground mt-1 line-clamp-2">{recipe.meta.description}</p>
            {recipe.meta.performance_headline && (
              <p className="text-xs text-muted-foreground/70 italic mt-1 leading-snug">{recipe.meta.performance_headline}</p>
            )}
            <div className="flex items-center gap-4 mt-2">
              <a
                href={`https://huggingface.co/${recipe.hf_id}`}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 text-xs text-muted-foreground hover:text-vllm-blue transition-colors"
              >
                <HuggingFaceIcon className="w-3.5 h-3.5" />
                View on HuggingFace
                <ExternalLink size={10} />
              </a>
            </div>
          </div>
          <CopyPage hfId={recipe.hf_id} labels={copyPageLabels} requireSelection={!!recipe.meta.supported_variants} />
        </div>

        {/* Tags — single row, no duplication */}
        <div className="flex flex-wrap gap-1.5">
          <Badge variant="outline" className="gap-1 text-xs capitalize">
            {recipe.model.architecture === "moe" ? <Layers size={11} /> : <Cpu size={11} />}
            {recipe.model.architecture}
          </Badge>
          <Badge variant="outline" className="text-xs">
            {recipe.model.parameter_count}
            {recipe.model.active_parameters && recipe.model.active_parameters !== recipe.model.parameter_count
              ? ` / ${recipe.model.active_parameters}`
              : ""}
          </Badge>
          {/* Context length means nothing for image / video / audio generation. */}
          {recipe.model.context_length > 0 && !recipe.meta.tasks?.includes("omni") && (
            <Badge variant="outline" className="text-xs">{recipe.model.context_length.toLocaleString()} ctx</Badge>
          )}
          {versionLink && <a
            href={versionLink.href}
            target="_blank"
            rel="noopener noreferrer"
            title={versionLink.title}
            className="inline-flex items-center rounded-md border border-border px-2 py-0.5 text-xs font-medium w-fit whitespace-nowrap transition-colors hover:border-vllm-blue/50 hover:text-vllm-blue"
          >
            vLLM{/^\d/.test(String(recipe.model.min_vllm_version ?? "")) ? ` ${recipe.model.min_vllm_version}+` : ""}
            {versionLink.nightly && <span className="ml-1 text-vllm-yellow">nightly</span>}
            <ExternalLink size={10} className="ml-1 opacity-50" />
          </a>}
          {recipe.meta.tasks?.includes("omni") && (
            <a
              href="https://github.com/vllm-project/vllm-omni"
              target="_blank"
              rel="noopener noreferrer"
              title="vLLM-Omni serves the generation (omni) path — nightly wheels"
              className="inline-flex items-center rounded-md border border-border px-2 py-0.5 text-xs font-medium w-fit whitespace-nowrap transition-colors hover:border-vllm-blue/50 hover:text-vllm-blue"
            >
              <OmniMark size={12} className="mr-1" />
              vLLM-Omni
              <span className="ml-1 text-vllm-yellow">nightly</span>
              <ExternalLink size={10} className="ml-1 opacity-50" />
            </a>
          )}
          {headerKinds.map(({ key, label, Icon }) => (
            <Badge key={key} variant="secondary" className="text-xs gap-1">
              {Icon && <Icon size={11} className="opacity-70" />}
              {label}
            </Badge>
          ))}
        </div>

        {derivation && (
          <div className="mt-3 rounded-lg border border-border bg-muted/40 px-3 py-2 text-xs leading-relaxed text-muted-foreground flex items-start gap-2">
            <Info size={13} className="mt-0.5 shrink-0" />
            <div className="space-y-1">
              <p>
                {brandsLabel(derivation.brands)} commands use the <span className="font-medium text-foreground">generic</span> variant:
                the same checkpoint with vLLM&apos;s defaults, derived from this recipe
                {derivation.owner && <>, which{" "}
                  <a href={`https://github.com/${derivation.owner}`} target="_blank" rel="noopener noreferrer" className="text-vllm-blue hover:underline">{derivation.owner}</a>{" "}
                  maintains for its own hardware</>}. They haven&apos;t been verified on {brandsLabel(derivation.brands)} hardware.
              </p>
              <p>
                <a href={derivation.contribute_url} target="_blank" rel="noopener noreferrer" className="text-vllm-blue hover:underline">
                  Contribute a verified {brandsLabel(derivation.brands)} recipe
                </a>
              </p>
            </div>
          </div>
        )}

        {/* A recipe whose variants list only some brands' hardware: say so,
            or its greyed pills read as "this model doesn't run there". */}
        {coverage && (
          <div className="mt-3 rounded-lg border border-border bg-muted/40 px-3 py-2 text-xs leading-relaxed text-muted-foreground flex items-start gap-2">
            <Info size={13} className="mt-0.5 shrink-0" />
            <div className="space-y-1">
              <p>
                This recipe covers only {brandsLabel(coverage.brands)} hardware
                {coverage.owner && <> and is maintained in{" "}
                  <a href={`https://github.com/${coverage.owner}`} target="_blank" rel="noopener noreferrer" className="text-vllm-blue hover:underline">{coverage.owner}</a></>}.
                {" "}It has no {brandsLabel(coverage.missing_brands)} configuration, so it doesn&apos;t say whether vLLM runs the model there.
              </p>
              <p className="flex flex-wrap gap-x-3 gap-y-1">
                {related.length > 0 && (
                  <span>
                    Related:{" "}
                    {related.map((r, i) => (
                      <span key={r.hf_id}>
                        {i > 0 && " · "}
                        <Link href={recipeHref(r)} className="text-vllm-blue hover:underline">{r.meta.title}</Link>
                      </span>
                    ))}
                  </span>
                )}
                <a href={coverage.contribute_url} target="_blank" rel="noopener noreferrer" className="text-vllm-blue hover:underline">
                  Contribute {brandsLabel(coverage.missing_brands)} support
                </a>
              </p>
            </div>
          </div>
        )}
      </header>

      {/* ── Command Builder ── */}
      <section id="recipe-builder" className="mb-10 scroll-mt-20">
        <Suspense fallback={recipe.meta.supported_variants
          ? <CommandFallback hfId={recipe.hf_id} />
          : <CommandFallback hfId={recipe.hf_id} summary={fallbackSummary} rendering={fallback.rendering} />}>
          <CommandBuilder recipe={toBuilderRecipe(recipe)} strategies={strategies} taxonomy={taxonomy} contextNotes={notes} />
        </Suspense>
      </section>

      {/* ── Reference sections ── */}
      <section className="space-y-3">
        <GuideLinks>
          <div className="space-y-3">
            <ReferenceTabs {...sectionProps} defaultHardware={fallback.selection.hardware} guide={guide ? <GuideMarkdown>{guide}</GuideMarkdown> : null} />
          </div>
        </GuideLinks>
      </section>

      {/* ── Footer ── */}
      <footer className="mt-10 pt-4 border-t border-border text-sm text-muted-foreground flex flex-wrap gap-x-4 gap-y-2">
        <span>Updated {recipe.meta.date_updated}</span>
        <a
          href={recipe.source?.edit_url || `https://github.com/vllm-project/recipes/edit/main/models/${recipe.hf_org}/${recipe.hf_repo}.yaml`}
          className="inline-flex items-center gap-1 hover:text-foreground transition-colors"
        >
          <Pencil size={12} /> Edit recipe
        </a>
        {recipe.source?.overlays?.map((o) => o.edit_url && (
          <a
            key={o.path}
            href={o.edit_url}
            className="inline-flex items-center gap-1 hover:text-foreground transition-colors"
          >
            <Pencil size={12} /> Edit {o.source} overlay
          </a>
        ))}
        {recipe.source?.sha && (
          <a
            href={`https://github.com/${recipe.source.repo}/blob/${recipe.source.sha}/${recipe.source.path}`}
            className="font-mono hover:text-foreground transition-colors"
          >
            {recipe.source.repo}@{recipe.source.sha.slice(0, 7)}
          </a>
        )}
        <a
          href="https://github.com/vllm-project/recipes/issues"
          className="inline-flex items-center gap-1 hover:text-foreground transition-colors"
        >
          <Bug size={12} /> Report issue
        </a>
        <DeployDialog platforms={enabledPlatforms} hfId={recipe.hf_id} />
        {related.length > 0 && (
          <span className="basis-full mt-1">
            Related:{" "}
            {related.map((r, i) => (
              <span key={r.hf_id}>
                {i > 0 && " · "}
                <Link href={recipeHref(r)} className="text-vllm-blue hover:underline">{r.meta.title}</Link>
              </span>
            ))}
          </span>
        )}
        {changes.length > 0 && (
          <div className="basis-full mt-1">
            Recent changes:
            <ul className="mt-1 space-y-0.5">
              {changes.slice(0, 5).map((e) => (
                <li key={e.sha}>
                  {e.date.slice(0, 10)}{" "}
                  <a href={changeUrl(e)} className="hover:text-foreground transition-colors">
                    {e.title}{e.pr && ` #${e.pr}`}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        )}
      </footer>
    </main>
  );
}

function HeadingLink({ id }) {
  return (
    <a href={`#${id}`} data-guide-link className="guide-heading-link" aria-label="Copy link to this section" title="Copy link to this section">
      <Link2 size={16} aria-hidden="true" />
    </a>
  );
}

const guideComponents = {
  ...Object.fromEntries(
    ["h1", "h2", "h3", "h4", "h5", "h6"].map((Tag) => [Tag, function GuideHeading({ id, children }) {
      return <Tag id={id}>{children}{id && <HeadingLink id={id} />}</Tag>;
    }])
  ),
  // A wide table scrolls inside its own box instead of widening the page on a phone.
  table: function GuideTable({ children }) {
    return <div className="guide-table"><table>{children}</table></div>;
  },
  // Shell fences get the same restrained highlighting as the command builder,
  // minus the accent on JSON "model" values that every request example repeats;
  // other languages and inline code render as before.
  code: function GuideCode({ node: _node, className, children, ...rest }) {
    const lang = className?.match(/language-(\w+)/)?.[1];
    if (!lang || !SHELL_LANGS.has(lang)) return <code className={className} {...rest}>{children}</code>;
    return <code className={className}><ShellCode jsonModel={false}>{children}</ShellCode></code>;
  },
};

function GuideMarkdown({ children, prefix = "" }) {
  return (
    <Markdown remarkPlugins={guideRemarkPlugins} rehypePlugins={guideRehypePluginsFor(prefix)} components={guideComponents}>
      {children}
    </Markdown>
  );
}

// github-slugger's rule (what rehype-slug uses) for plain heading text.
function slugify(text) {
  return text.toLowerCase().replace(/[`*~]/g, "").replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s/g, "-");
}

// The ## – #### headings of a Markdown string, with the ids rehype-slug gives them.
function markdownToc(md, prefix = "") {
  const seen = new Map();
  let fence = false;
  const out = [];
  for (const line of md.split("\n")) {
    if (/^\s*```/.test(line)) fence = !fence;
    const m = !fence && line.match(/^#{2,4}\s+(.+?)\s*$/);
    if (!m) continue;
    const text = m[1].replace(/[`*]/g, "");
    const base = slugify(text);
    const n = seen.get(base) || 0;
    seen.set(base, n + 1);
    out.push({ text, id: `${prefix}${n ? `${base}-${n}` : base}` });
  }
  return out;
}
