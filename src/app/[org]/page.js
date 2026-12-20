import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { getAllRecipes, getRecipesByOrg } from "@/lib/recipes";
import { getProviderLogo, getProviderLogoClass, getProviderDisplayName } from "@/lib/providers";
import { primaryRecipeTask, recipeHref } from "@/lib/recipe-utils";
import { siteUrl } from "@/lib/site-url";
import { Badge } from "@/components/ui/badge";
import { ExternalLink, Cpu } from "lucide-react";
import { TASK_ICON, TASK_LABEL } from "@/components/recipes/task-icons";
import { buildBreadcrumbLd, jsonLdScript } from "@/lib/jsonld";
import { vllmVersionText } from "@/lib/command-synthesis";

export async function generateStaticParams() {
  const recipes = getAllRecipes();
  const orgs = [...new Set(recipes.map((r) => r.hf_org))];
  return orgs.map((org) => ({ org }));
}

export async function generateMetadata({ params }) {
  const { org } = await params;
  const displayName = getProviderDisplayName(org);
  const count = getRecipesByOrg(org).length;
  const description = `vLLM serve recipes for ${displayName} models — ${count} recipe${count === 1 ? "" : "s"} with hardware-tuned commands.`;
  const ogUrl = `/og?title=${encodeURIComponent(displayName)}&subtitle=${encodeURIComponent(
    `${count} recipe${count === 1 ? "" : "s"}`
  )}&path=${encodeURIComponent(`/${org}`)}`;
  // Page <title> "{displayName} on vLLM" + layout template " | vLLM Recipes"
  // would double the brand. Use absolute and include the count for tab UX.
  const titleText = `${displayName} on vLLM — ${count} recipe${count === 1 ? "" : "s"}`;
  return {
    title: { absolute: titleText },
    description,
    openGraph: {
      type: "website",
      title: titleText,
      description,
      url: `/${org}`,
      images: [{ url: ogUrl, width: 1200, height: 630, alt: displayName }],
    },
    twitter: {
      card: "summary_large_image",
      title: titleText,
      description,
      images: [ogUrl],
    },
    alternates: { canonical: `/${org}` },
  };
}

// Task → icon + display label
const TASK_META = Object.fromEntries(
  Object.keys(TASK_ICON).map((t) => [t, { icon: TASK_ICON[t], label: TASK_LABEL[t] }]),
);
const TASK_ORDER = ["multimodal", "text", "omni", "embedding"];

export default async function OrgPage({ params }) {
  const { org } = await params;
  const models = getRecipesByOrg(org);
  if (models.length === 0) notFound();
  const canonicalOrg = models[0].hf_org;
  if (org !== canonicalOrg) {
    redirect(`/${canonicalOrg}`);
  }

  const logo = getProviderLogo(org);
  const displayName = getProviderDisplayName(org);

  // Group by capability, independently of the order of meta.tasks.
  const groups = {};
  for (const m of models) {
    const task = primaryRecipeTask(m);
    if (!groups[task]) groups[task] = [];
    groups[task].push(m);
  }
  // Within each group, sort by HF release date desc (fallback: date_updated desc)
  const modelTs = (m) => {
    const t = m.hf_released ? Date.parse(m.hf_released) : NaN;
    return Number.isFinite(t) ? t : Date.parse(m.meta.date_updated) || 0;
  };
  for (const list of Object.values(groups)) {
    list.sort((a, b) => modelTs(b) - modelTs(a));
  }
  const orderedGroups = TASK_ORDER
    .filter((t) => groups[t])
    .map((t) => [t, groups[t]]);
  // Any task not in TASK_ORDER gets appended at the end
  for (const t of Object.keys(groups)) {
    if (!TASK_ORDER.includes(t)) orderedGroups.push([t, groups[t]]);
  }

  const breadcrumbLd = {
    "@context": "https://schema.org",
    ...buildBreadcrumbLd([
      { name: "vLLM Recipes", url: "/" },
      { name: displayName, url: `/${org}` },
    ]),
  };

  return (
    <main className="py-8">
      <script
        type="application/ld+json"
        // eslint-disable-next-line react/no-danger
        dangerouslySetInnerHTML={jsonLdScript(breadcrumbLd)}
      />
      <header className="mb-8 flex items-center gap-4">
        {logo ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={logo} alt="" width={56} height={56} className={`rounded-xl shrink-0 ${getProviderLogoClass(org)}`} />
        ) : (
          <div className="w-14 h-14 rounded-xl bg-muted flex items-center justify-center text-2xl font-bold text-muted-foreground">
            {displayName.charAt(0)}
          </div>
        )}
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{displayName}</h1>
          <div className="flex items-center gap-3 mt-1 text-sm text-muted-foreground">
            <span className="font-mono text-xs">{org}</span>
            <span>·</span>
            <span>{models.length} recipe{models.length > 1 ? "s" : ""}</span>
            <a
              href={`https://huggingface.co/${org}`}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-xs hover:text-foreground transition-colors"
            >
              HuggingFace
              <ExternalLink size={10} />
            </a>
          </div>
        </div>
      </header>

      <div className="space-y-8">
        {orderedGroups.map(([task, list]) => {
          const tmeta = TASK_META[task];
          const Icon = tmeta?.icon || Cpu;
          return (
            <section key={task}>
              <div className="flex items-center gap-2 mb-3">
                <Icon size={14} className="text-muted-foreground" />
                <h2 className="text-sm font-semibold uppercase tracking-widest text-muted-foreground">
                  {tmeta?.label || task}
                </h2>
                <span className="text-xs text-muted-foreground/60 tabular-nums">{list.length}</span>
              </div>
              <div className="border border-border rounded-xl divide-y divide-border/60 overflow-hidden">
                {list.map((r) => (
                  <ModelRow key={r.hf_id} recipe={r} />
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </main>
  );
}

function ModelRow({ recipe }) {
  const { meta, model, variants, hf_repo } = recipe;
  // Show capabilities other than the task used for grouping.
  const primaryTask = primaryRecipeTask(recipe);
  const secondaryTasks = (meta.tasks || []).filter((task) => task !== primaryTask);

  return (
    <Link
      href={recipeHref(recipe)}
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-4 py-3 hover:bg-muted/40 transition-all group"
    >
      <div className="min-w-[220px] shrink-0">
        <div className="text-sm font-semibold font-mono group-hover:text-vllm-blue transition-colors">
          {hf_repo || meta.title}
        </div>
        <div className="text-xs text-muted-foreground font-mono">
          {model.parameter_count}
          {model.active_parameters && model.active_parameters !== model.parameter_count
            ? ` / ${model.active_parameters}`
            : ""}
        </div>
      </div>

      <Badge variant="outline" className="text-[10px] capitalize">{model.architecture}</Badge>

      {secondaryTasks.length > 0 && (
        <div className="flex items-center gap-1 text-muted-foreground/70">
          {secondaryTasks.map((t) => {
            const tm = TASK_META[t];
            const TIcon = tm?.icon || Cpu;
            return (
              <span
                key={t}
                title={`Also: ${tm?.label || t}`}
                className="inline-flex items-center"
              >
                <TIcon size={12} />
              </span>
            );
          })}
        </div>
      )}

      <div className="flex gap-1 flex-wrap">
        {Object.entries(variants || {}).map(([name, v]) => (
          <span
            key={name}
            className="inline-flex items-center gap-0.5 rounded bg-muted px-1.5 py-0.5 text-[10px] font-mono"
          >
            <span className="font-semibold">{v.precision?.toUpperCase()}</span>
            <span className="text-muted-foreground">{v.vram_minimum_gb}G</span>
          </span>
        ))}
      </div>

      {vllmVersionText(model) && (
        <span className="text-[10px] text-muted-foreground ml-auto shrink-0 tabular-nums">v{vllmVersionText(model)}</span>
      )}
      <span className="text-muted-foreground/40 group-hover:text-vllm-blue group-hover:translate-x-0.5 transition-all">&rarr;</span>
    </Link>
  );
}
