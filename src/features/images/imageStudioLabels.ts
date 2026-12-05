/**
 * Localized labels and hints for Image Studio's quality tiers, samplers and diffusion caches. The config arrays in
 * src/constants/image.ts stay English-only (shared with non-React call sites); the visible label is resolved here
 * so the Studio renders the chosen locale.
 */
import type { TFunction } from "i18next";
import { IMAGE_QUALITY_PRESETS, IMAGE_SAMPLERS } from "../../constants";

interface CacheStrategyText {
  id: string;
  label: string;
  hint?: string;
}

export interface ImageStudioLabels {
  qualityLabelFor: (id: string) => string;
  qualityHintFor: (id: string) => string;
  samplerLabelFor: (id: string) => string;
  samplerHintFor: (id: string) => string;
  cacheStrategyLabelFor: (id: string) => string;
  cacheStrategyHintFor: (id: string) => string;
}

export function imageStudioLabels(t: TFunction<"studio">, cacheStrategies: readonly CacheStrategyText[]): ImageStudioLabels {
  return {
    qualityLabelFor: (id) =>
      t(`imageStudio.quality.${id}.label`, {
        defaultValue:
          IMAGE_QUALITY_PRESETS.find((p) => p.id === id)?.label ?? id,
      }),
    qualityHintFor: (id) =>
      t(`imageStudio.quality.${id}.hint`, {
        defaultValue:
          IMAGE_QUALITY_PRESETS.find((p) => p.id === id)?.hint ?? "",
      }),
    samplerLabelFor: (id) =>
      t(`imageStudio.samplers.${id}.label`, {
        defaultValue:
          IMAGE_SAMPLERS.find((s) => s.id === id)?.label ?? id,
      }),
    samplerHintFor: (id) =>
      t(`imageStudio.samplers.${id}.hint`, {
        defaultValue:
          IMAGE_SAMPLERS.find((s) => s.id === id)?.hint ?? "",
      }),
    cacheStrategyLabelFor: (id) =>
      t(`imageStudio.cacheStrategies.${id}.label`, {
        defaultValue:
          cacheStrategies.find((s) => s.id === id)?.label ?? id,
      }),
    cacheStrategyHintFor: (id) =>
      t(`imageStudio.cacheStrategies.${id}.hint`, {
        defaultValue:
          cacheStrategies.find((s) => s.id === id)?.hint ?? "",
      }),
  };
}
