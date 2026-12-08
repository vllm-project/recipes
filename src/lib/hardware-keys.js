// Hardware-keyed map lookup, shared by command-synthesis.js and
// recipe-presets.js (which command-synthesis imports, so neither can import
// the other for it).

/**
 * Normalize gpu_generation to a single string for hardware_overrides lookup.
 */
export function normalizeGeneration(gen) {
  if (Array.isArray(gen)) {
    // ada/blackwell consumer cards → use first
    return gen[0];
  }
  return gen;
}

/**
 * Resolve a hardware-keyed map: exact GPU id > generation > brand (lowercase)
 * > `default`. The first key present wins; undefined when none match. Shared
 * by variant `tp` maps and `strategy_hardware` gates.
 */
export function hardwareKeyedValue(map, hwProfile, hwProfileId) {
  if (!map || typeof map !== "object") return undefined;
  const gen = normalizeGeneration(hwProfile?.generation || hwProfile?.gpu_generation);
  const brand = typeof hwProfile?.brand === "string" ? hwProfile.brand.toLowerCase() : null;
  return (hwProfileId != null ? map[hwProfileId] : undefined)
    ?? (gen ? map[gen] : undefined)
    ?? (brand ? map[brand] : undefined)
    ?? map.default;
}
