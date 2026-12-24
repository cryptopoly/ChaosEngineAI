/**
 * What the closed "Launch settings" group in Select Model says (D0177): one line of the current values, and how
 * many of them differ from the app's defaults (the "N changed" mark and what Reset puts back).
 */
import { emptyLaunchPreferences } from "../defaults";
import type { LaunchPreferences } from "../types";
import { NATIVE_KV_TYPES } from "./NativeKvTypeField";
import { changedCount } from "./studioSummary";

export const LAUNCH_SETTING_KEYS = [
  "contextTokens",
  "maxTokens",
  "temperature",
  "cacheStrategy",
  "cacheBits",
  "fp16Layers",
  "fusedAttention",
  "fitModelInMemory",
  "speculativeDecoding",
  "treeBudget",
  "kvBudget",
  "vision",
] as const satisfies ReadonlyArray<keyof LaunchPreferences>;

/** The cache is one choice: its bits and FP16 layers follow the strategy (the native cache has neither). */
const CACHE_KEYS: ReadonlyArray<keyof LaunchPreferences> = ["cacheStrategy", "cacheBits", "fp16Layers"];
const COUNTED_KEYS = LAUNCH_SETTING_KEYS.filter((key) => !CACHE_KEYS.includes(key));

/**
 * The defaults for one model: the app's, with the context held to what the model can take. FP16 layers are 0, as
 * the launch settings hold them for the native cache.
 */
export function launchDefaultsFor(maxContext?: number | null): LaunchPreferences {
  const contextTokens = maxContext && maxContext < emptyLaunchPreferences.contextTokens
    ? maxContext
    : emptyLaunchPreferences.contextTokens;
  return { ...emptyLaunchPreferences, contextTokens, fp16Layers: 0 };
}

/** `moeLayers`: the "experts in system RAM" value chosen for this model (null: automatic, the default). */
export function launchSettingsChanged(settings: LaunchPreferences, maxContext?: number | null, moeLayers?: number | null): number {
  const defaults = launchDefaultsFor(maxContext);
  return changedCount(settings, defaults, COUNTED_KEYS)
    + (settings.cacheStrategy !== defaults.cacheStrategy || settings.cacheBits !== defaults.cacheBits ? 1 : 0)
    + (moeLayers != null ? 1 : 0);
}

/** What these settings change in the saved ones, or null. The saved ones leave out what the backend does not keep. */
export function changedLaunchSettings(used: LaunchPreferences, saved: LaunchPreferences): Partial<LaunchPreferences> | null {
  const changed = LAUNCH_SETTING_KEYS.filter((key) => key in saved && used[key] !== undefined && used[key] !== saved[key]);
  return changed.length > 0 ? Object.fromEntries(changed.map((key) => [key, used[key]])) : null;
}

export function contextLabel(tokens: number): string {
  return tokens >= 1024 ? `${Math.round(tokens / 1024)}K` : String(tokens);
}

/** The names the cache strategies go by when the system's list is not at hand (CHAT-17: one spelling everywhere). */
const STRATEGY_NAMES: Record<string, string> = {
  native: "Native f16",
  turboquant: "TurboQuant",
  triattention: "TriAttention",
};

/** "Native f16", "Native q8_0", "TurboQuant 3-bit": the strategy's own name when the list has it. */
export function cacheLabel(
  settings: Pick<LaunchPreferences, "cacheStrategy" | "cacheBits">,
  strategies: ReadonlyArray<{ id: string; name: string }> | undefined,
): string {
  const name = strategies?.find((strategy) => strategy.id === settings.cacheStrategy)?.name
    ?? STRATEGY_NAMES[settings.cacheStrategy] ?? settings.cacheStrategy;
  if (settings.cacheBits <= 0) return name;
  if (settings.cacheStrategy !== "native") return `${name} ${settings.cacheBits}-bit`;
  // The native cache held in q8_0 or q4_0 (llama.cpp): the name's own "f16" would be wrong.
  const type = NATIVE_KV_TYPES.find((entry) => entry.bits === settings.cacheBits)?.label;
  return type ? `${name.replace(/\s*f16$/i, "")} ${type}` : name;
}
