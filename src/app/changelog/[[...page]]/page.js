import Link from "next/link";
import { notFound } from "next/navigation";
import { getAllRecipes } from "@/lib/recipes";
import { changelog, changeUrl, commitUrl } from "@/lib/changelog";

const PAGE_SIZE = 100;
const MAX_RECIPES = 10;
const PAGES = Math.max(1, Math.ceil(changelog.length / PAGE_SIZE));

// /changelog is page 1; /changelog/page/<n> the older ones (two segments
// would match the recipe-page rewrites in next.config.mjs).
const pageHref = (n) => (n === 1 ? "/changelog" : `/changelog/page/${n}`);

export const dynamicParams = false;

export function generateStaticParams() {
  return Array.from({ length: PAGES }, (_, i) => ({ page: i ? ["page", String(i + 1)] : [] }));
}

async function pageNumber(params) {
  const { page = [] } = await params;
  if (!page.length) return 1;
  const n = Number(page[1]);
  if (page.length !== 2 || page[0] !== "page" || !Number.isInteger(n) || n < 2 || n > PAGES) notFound();
  return n;
}

export async function generateMetadata({ params }) {
  const n = await pageNumber(params);
  return {
    title: n === 1 ? "Changelog" : `Changelog (page ${n})`,
    description: "Every change to the vLLM recipes, commit by commit, across vLLM, vLLM-Omni, vLLM-Ascend, and vLLM-Metal.",
    alternates: { canonical: pageHref(n) },
  };
}

export default async function ChangelogPage({ params }) {
  const n = await pageNumber(params);
  const live = new Set(getAllRecipes().map((r) => r.hf_id));
  const shown = changelog.slice((n - 1) * PAGE_SIZE, n * PAGE_SIZE);
  const days = Object.entries(Object.groupBy(shown, (e) => e.date.slice(0, 10)));

  return (
    <main className="max-w-4xl mx-auto px-4 sm:px-6 py-8">
      <header className="mb-6">
        <h1 className="text-xl font-semibold tracking-tight">Changelog</h1>
        <p className="text-sm text-muted-foreground mt-1">
          {changelog.length} commits that changed recipes in their source repos, newest first.
        </p>
      </header>
      {days.map(([day, entries]) => (
        <section key={day} className="mb-6">
          <h2 className="text-sm font-semibold text-muted-foreground mb-1">{day}</h2>
          <ul className="divide-y divide-border border-y border-border">
            {entries.map((e) => (
              <li key={e.sha} className="py-2.5">
                <a href={changeUrl(e)} className="text-sm hover:text-vllm-blue transition-colors">
                  {e.title}
                  {e.pr && <span className="text-muted-foreground"> #{e.pr}</span>}
                </a>
                <div className="mt-1 text-xs text-muted-foreground flex flex-wrap gap-x-3 gap-y-1">
                  {e.recipes.slice(0, MAX_RECIPES).map((r) => (
                    <span key={r.id}>
                      {live.has(r.id)
                        ? <Link href={`/${r.id}`} className="text-vllm-blue hover:underline">{r.id}</Link>
                        : r.id}
                      {r.status === "added" && " (new)"}
                    </span>
                  ))}
                  {e.recipes.length > MAX_RECIPES && <span>+{e.recipes.length - MAX_RECIPES} more</span>}
                  <a href={commitUrl(e)} className="font-mono hover:text-foreground transition-colors">
                    {e.repo.split("/")[1]}@{e.sha.slice(0, 7)}
                  </a>
                  <span>{e.author}</span>
                </div>
              </li>
            ))}
          </ul>
        </section>
      ))}
      {PAGES > 1 && (
        <nav aria-label="Changelog pages" className="flex items-center justify-between text-sm text-muted-foreground">
          {n > 1 ? <Link href={pageHref(n - 1)} className="text-vllm-blue hover:underline">← Newer</Link> : <span />}
          <span>Page {n} of {PAGES}</span>
          {n < PAGES ? <Link href={pageHref(n + 1)} className="text-vllm-blue hover:underline">Older →</Link> : <span />}
        </nav>
      )}
    </main>
  );
}
