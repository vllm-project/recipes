// GitHub REST API GET. GITHUB_TOKEN is optional (raises the rate limit).
export async function gh(apiPath) {
  const headers = { Accept: "application/vnd.github+json", "User-Agent": "vllm-recipes-sync" };
  if (process.env.GITHUB_TOKEN) headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  const res = await fetch(`https://api.github.com${apiPath}`, { headers });
  if (!res.ok) throw new Error(`GitHub API ${apiPath}: ${res.status} ${await res.text()}`);
  return res.json();
}
