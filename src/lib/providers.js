/**
 * Provider metadata keyed by HuggingFace org.
 *
 * logo: path to local avatar served from /public/providers/.
 * Logos are downloaded at build time by scripts/fetch-provider-logos.mjs
 * (fetched from HuggingFace) — so the file URL always comes from our own
 * domain, making it globally accessible even where HF CDN is blocked.
 *
 * Extensions (png vs jpeg) match what HF serves for each org.
 */
export const PROVIDERS = {
  "deepseek-ai":     { display_name: "DeepSeek",                logo: "/providers/deepseek-ai.png" },
  "Qwen":            { display_name: "Qwen",                    logo: "/providers/Qwen.png" },
  "moonshotai":      { display_name: "Moonshot AI",             logo: "/providers/moonshotai.jpeg" },
  "meta-llama":      { display_name: "Meta",                    logo: "/providers/meta-llama.png" },
  "Google":          { display_name: "Google",                  logo: "/providers/Google.png" },
  "google":          { display_name: "Google",                  logo: "/providers/Google.png" },
  "microsoft":       { display_name: "Microsoft",               logo: "/providers/microsoft.png" },
  "mistralai":       { display_name: "Mistral AI",              logo: "/providers/mistralai.png" },
  "nvidia":          { display_name: "NVIDIA",                  logo: "/providers/nvidia.png" },
  "openai":          { display_name: "OpenAI",                  logo: "/providers/openai.png", invertInDark: true },
  "MiniMaxAI":       { display_name: "MiniMax",                 logo: "/providers/MiniMaxAI.jpeg" },
  "zai-org":         { display_name: "GLM (Z-AI)",              logo: "/providers/zai-org.png" },
  "baidu":           { display_name: "Ernie (Baidu)",           logo: "/providers/baidu.png" },
  "arcee-ai":        { display_name: "Arcee AI",                logo: "/providers/arcee-ai.png" },
  "inclusionAI":     { display_name: "inclusionAI",             logo: "/providers/inclusionAI.jpeg" },
  "fishaudio":       { display_name: "Fish Audio",              logo: "/providers/fishaudio.png" },
  "bosonai":         { display_name: "Boson AI",                logo: "/providers/bosonai.png" },
  "OpenMOSS-Team":   { display_name: "OpenMOSS",                logo: "/providers/OpenMOSS-Team.png" },
  "IndexTeam":       { display_name: "IndexTeam",               logo: "/providers/IndexTeam.png" },
  "OpenGVLab":       { display_name: "InternVL (OpenGVLab)",    logo: "/providers/OpenGVLab.jpeg" },
  "internlm":        { display_name: "InternLM",                logo: "/providers/internlm.png" },
  "jinaai":          { display_name: "Jina AI",                 logo: "/providers/jinaai.png" },
  "PaddlePaddle":    { display_name: "PaddlePaddle",            logo: "/providers/PaddlePaddle.png" },
  "pfnet":           { display_name: "Preferred Networks",       logo: "/providers/pfnet.png" },
  "ByteDance-Seed":  { display_name: "Seed (ByteDance)",        logo: "/providers/ByteDance-Seed.png" },
  "tencent":         { display_name: "Hunyuan (Tencent)",       logo: "/providers/tencent.png" },
  "XiaomiMiMo":      { display_name: "MiMo (Xiaomi)",            logo: "/providers/XiaomiMiMo.jpeg" },
  "Wan-AI":          { display_name: "Wan (Alibaba)",            logo: "/providers/Wan-AI.png" },
  "meituan-longcat": { display_name: "LongCat (Meituan)",        logo: "/providers/meituan-longcat.png" },
  "stabilityai":     { display_name: "Stability AI",             logo: "/providers/stabilityai.png" },
  "stepfun-ai":      { display_name: "StepFun",                  logo: "/providers/stepfun-ai.png" },
  "poolside":        { display_name: "Poolside",                 logo: "/providers/poolside.png" },
  "JetBrains":       { display_name: "JetBrains",                 logo: "/providers/JetBrains.png" },
  "openbmb":         { display_name: "MiniCPM (OpenBMB)",          logo: "/providers/openbmb.png" },
  "LiquidAI":        { display_name: "Liquid AI",                  logo: "/providers/LiquidAI.png" },
  "Lightricks":      { display_name: "Lightricks",                 logo: "/providers/Lightricks.webp" },
  "thinkingmachines":{ display_name: "Thinking Machines Lab",         logo: "/providers/thinkingmachines.png" },
  "RedHatAI":        { display_name: "Red Hat AI",                    logo: "/providers/RedHatAI.png" },
  "mindlab-research":{ display_name: "MindLab Research",               logo: "/providers/mindlab-research.png" },
  "dots-studio":     { display_name: "Dots",                           logo: "/providers/dots-studio.png" },
  "meta-models":     { display_name: "Muse (Meta)",                     logo: "/providers/meta-models.png" },
  "IFM":             { display_name: "IFM",                     logo: "/providers/IFM.png" },
  "bharatgenai":     { display_name: "BharatGen",                logo: "/providers/bharatgenai.jpeg" },
  "vllm-sr":         { display_name: "vLLM Semantic Router",     logo: "/providers/vllm-sr.png" },
  "black-forest-labs": { display_name: "Black Forest Labs",     logo: "/providers/black-forest-labs.png" },
  "reflection":      { display_name: "Reflection AI",            logo: "/providers/reflection.png" },
  "ricursiveAI":     { display_name: "Ricursive Intelligence",   logo: "/providers/ricursiveAI.png" },
  "RecursiveSI":     { display_name: "RecursiveSI",              logo: "/providers/RecursiveSI.png", invertInLight: true },
  "ibm-granite":     { display_name: "IBM Granite",              logo: "/providers/ibm-granite.png" },
  "autotrust":       { display_name: "AutoTrust",                logo: "/providers/autotrust.jpeg" },
  "adventists-ai":   { display_name: "Adventists AI",            logo: "/providers/adventists-ai.jpeg" },
  "Amazon-FMR":      { display_name: "Amazon FMR",               logo: "/providers/Amazon-FMR.png" },
  "GensPI":          { display_name: "Vidu (Shengshu Technology)", logo: "/providers/GensPI.png" },
  "Zyphra":          { display_name: "Zyphra",                  logo: "/providers/Zyphra.png" },
  "PrimeIntellect":  { display_name: "Prime Intellect",          logo: "/providers/PrimeIntellect.jpeg" },
  "sand-ai":         { display_name: "Sand AI",                  logo: "/providers/sand-ai.jpeg" },
};

export function getProviderLogo(hfOrg) {
  return PROVIDERS[hfOrg]?.logo || null;
}

// Monochrome logos disappear on one theme's background: OpenAI's pure-black
// mark on dark (`invertInDark`), RecursiveSI's white-on-transparent mark on
// light (`invertInLight`). Flip them with `invert` for that theme.
export function getProviderLogoClass(hfOrg) {
  const p = PROVIDERS[hfOrg];
  if (p?.invertInDark) return "dark:invert";
  if (p?.invertInLight) return "invert dark:invert-0";
  return "";
}

export function getProviderDisplayName(hfOrg) {
  return PROVIDERS[hfOrg]?.display_name || hfOrg;
}
