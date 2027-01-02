function headers() {
  const h = { Accept: "application/vnd.github+json", "User-Agent": "vllm-recipes-sync" };
  if (process.env.GITHUB_TOKEN) h.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  return h;
}

// GitHub REST API GET. GITHUB_TOKEN is optional (raises the rate limit).
export async function gh(apiPath) {
  const res = await fetch(`https://api.github.com${apiPath}`, { headers: headers() });
  if (!res.ok) throw new Error(`GitHub API ${apiPath}: ${res.status} ${await res.text()}`);
  return res.json();
}

// GitHub GraphQL query. Needs GITHUB_TOKEN.
export async function ghGraphql(query) {
  const res = await fetch("https://api.github.com/graphql", {
    method: "POST", headers: headers(), body: JSON.stringify({ query }),
  });
  const body = await res.json();
  if (!res.ok || body.errors) throw new Error(`GitHub GraphQL: ${res.status} ${JSON.stringify(body.errors || body)}`);
  return body.data;
}
