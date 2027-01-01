// Keep the concrete profile ID as the source of truth for URLs, commands and VRAM.
export function groupGpuCounts(profiles, activeId, preferredCount, canSelect) {
  const groups = new Map();
  for (const entry of profiles) {
    const [id, profile] = entry;
    const key = profile.gpu_model || id;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(entry);
  }
  return Array.from(groups.values(), (choices) => {
    choices.sort((a, b) => a[1].gpu_count - b[1].gpu_count);
    const active = choices.find(([id]) => id === activeId);
    const enabled = choices.filter(([id, profile]) => canSelect(id, profile));
    const target = active || enabled.find(([, p]) => p.gpu_count === preferredCount)
      || enabled.at(-1) || choices[0];
    return { target, choices };
  });
}
