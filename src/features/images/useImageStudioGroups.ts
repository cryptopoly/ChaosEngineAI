/**
 * Image Studio's two option groups (D0175): the "Recommended for this machine" appliers and the values they read,
 * the run estimate's basis, each closed group's summary, its "N changed" count against what the Studio opens
 * with for this model, and the Reset that puts those values back.
 */
import { useMemo } from "react";
import type { TFunction } from "i18next";
import {
  clampStudioSide,
  recommendationRows,
  type RecommendationAppliers,
  type RecommendationCurrent,
} from "../../components/recommendedSettings";
import { runEstimateBasis, summaryLine } from "../../components/studioSummary";
import { IMAGE_CACHE_STRATEGY_DEFAULT_THRESH, IMAGE_QUALITY_PRESETS, IMAGE_SAMPLERS } from "../../constants";
import type { ImageCacheStrategyId, ImageQualityPreset, ImageSamplerId } from "../../types";
import { IMAGE_ASPECTS, fitsLimit, sizeForPixels, type Aspect } from "../../utils/sizePresets";
import { isPresetSize } from "./imageStudioSizes";
import type { ImageStudioLabels } from "./imageStudioLabels";
import type { ImageStudioModel } from "./useImageStudioModel";
import type { ImageStudioTabProps } from "./imageStudioProps";

/** The start-image strength the Studio opens with (`useImageState`); Reset puts it back. */
export const DEFAULT_REFERENCE_STRENGTH = 0.4;

type GroupProps = Pick<
  ImageStudioTabProps,
  | "selectedImageVariant"
  | "imageSteps" | "onImageStepsChange"
  | "imageGuidance" | "onImageGuidanceChange"
  | "imageWidth" | "onImageWidthChange"
  | "imageHeight" | "onImageHeightChange"
  | "imageQualityPreset" | "onApplyImageQuality"
  | "imageSampler" | "onImageSamplerChange"
  | "imageCacheStrategy" | "onImageCacheStrategyChange"
  | "imageCacheRelL1Thresh" | "onImageCacheRelL1ThreshChange"
  | "imageCfgDecay" | "onImageCfgDecayChange"
  | "imagePreviewVae" | "onImagePreviewVaeChange"
  | "imageFp8LayerwiseCasting" | "onImageFp8LayerwiseCastingChange"
  | "imageBatchSize" | "onImageBatchSizeChange"
  | "imageUseRandomSeed" | "onImageUseRandomSeedChange"
  | "imageSeedInput"
  | "imageNegativePrompt" | "onImageNegativePromptChange"
  | "imageReferences"
  | "imageReferenceStrength" | "onImageReferenceStrengthChange"
>;

interface GroupContext {
  t: TFunction<"studio">;
  model: ImageStudioModel;
  labels: ImageStudioLabels;
  activeImageAspect: Aspect | null;
  activeImageMegapixels: { mp: number } | null;
  setSize: (width: number, height: number) => void;
}

export function useImageStudioGroups(props: GroupProps, { t, model, labels, activeImageAspect, activeImageMegapixels, setSize }: GroupContext) {
  const {
    selectedImageVariant,
    imageSteps, onImageStepsChange, imageGuidance, onImageGuidanceChange,
    imageWidth, onImageWidthChange, imageHeight, onImageHeightChange,
    imageQualityPreset, onApplyImageQuality, imageSampler, onImageSamplerChange,
    imageCacheStrategy, onImageCacheStrategyChange, imageCacheRelL1Thresh, onImageCacheRelL1ThreshChange,
    imageCfgDecay, onImageCfgDecayChange, imagePreviewVae, onImagePreviewVaeChange,
    imageFp8LayerwiseCasting, onImageFp8LayerwiseCastingChange,
    imageBatchSize, onImageBatchSizeChange, imageUseRandomSeed, onImageUseRandomSeedChange, imageSeedInput,
    imageNegativePrompt, onImageNegativePromptChange, imageReferences, imageReferenceStrength, onImageReferenceStrengthChange,
  } = props;
  const {
    availableImageCacheStrategies, acceptsGuidance, fixedSteps, imageMaxSide, imageMinSide, imageSizeLimit,
    showSampler, showDiffusionCache, showCfgDecay, showPreviewVae, showFp8, defaultSteps, defaultGuidance,
  } = model;
  const { samplerLabelFor, cacheStrategyLabelFor } = labels;

  // "Recommended for this machine": the panel applies through the same setters as the
  // controls below, and only for settings this variant shows.
  const recommendationAppliers = useMemo<RecommendationAppliers>(() => {
    const allowedCache = new Set(availableImageCacheStrategies.map((strategy) => strategy.id as string));
    return {
      steps: fixedSteps ? undefined : onImageStepsChange,
      guidance: acceptsGuidance ? onImageGuidanceChange : undefined,
      width: (value) => onImageWidthChange(clampStudioSide(value, { maxSide: imageMaxSide, minSide: imageMinSide }, 1024)),
      height: (value) => onImageHeightChange(clampStudioSide(value, { maxSide: imageMaxSide, minSide: imageMinSide }, 1024)),
      qualityPreset: (value) => {
        if (IMAGE_QUALITY_PRESETS.some((preset) => preset.id === value)) onApplyImageQuality(value as ImageQualityPreset);
      },
      sampler: showSampler
        ? (value) => {
            if (IMAGE_SAMPLERS.some((sampler) => sampler.id === value)) onImageSamplerChange(value as ImageSamplerId);
          }
        : undefined,
      cacheStrategy: showDiffusionCache
        ? (value) => {
            if (allowedCache.has(value)) onImageCacheStrategyChange(value as ImageCacheStrategyId);
          }
        : undefined,
      cacheThreshold: showDiffusionCache ? onImageCacheRelL1ThreshChange : undefined,
      cfgDecay: showCfgDecay ? onImageCfgDecayChange : undefined,
      previewVae: showPreviewVae ? onImagePreviewVaeChange : undefined,
      fp8LayerwiseCasting: showFp8 ? onImageFp8LayerwiseCastingChange : undefined,
    };
  }, [
    availableImageCacheStrategies, acceptsGuidance, fixedSteps, imageMaxSide, imageMinSide, showSampler,
    showDiffusionCache, showCfgDecay, showPreviewVae, showFp8, onImageStepsChange,
    onImageGuidanceChange, onImageWidthChange, onImageHeightChange, onApplyImageQuality,
    onImageSamplerChange, onImageCacheStrategyChange, onImageCacheRelL1ThreshChange,
    onImageCfgDecayChange, onImagePreviewVaeChange, onImageFp8LayerwiseCastingChange,
  ]);
  const recommendationCurrent = useMemo<RecommendationCurrent>(() => ({
    steps: imageSteps,
    guidance: imageGuidance,
    width: imageWidth,
    height: imageHeight,
    qualityPreset: imageQualityPreset,
    sampler: imageSampler,
    cacheStrategy: imageCacheStrategy,
    cacheThreshold: imageCacheRelL1Thresh ?? IMAGE_CACHE_STRATEGY_DEFAULT_THRESH[imageCacheStrategy],
    cfgDecay: imageCfgDecay,
    previewVae: imagePreviewVae,
    fp8LayerwiseCasting: imageFp8LayerwiseCasting,
  }), [
    imageSteps, imageGuidance, imageWidth, imageHeight, imageQualityPreset, imageSampler,
    imageCacheStrategy, imageCacheRelL1Thresh, imageCfgDecay, imagePreviewVae, imageFp8LayerwiseCasting,
  ]);

  // Run estimate: the basis chip reads the same rows the recommended-settings panel shows.
  const estimateRows = recommendationRows(
    selectedImageVariant?.availableLocally ? selectedImageVariant.recommendedSettings : null,
    recommendationAppliers,
    recommendationCurrent,
  );
  const estimateBasis = runEstimateBasis(estimateRows, selectedImageVariant?.estimatedGenerationSeconds != null);

  // Value summaries on the Options / Expert disclosures: only what differs from the defaults.
  const labelValue = (label: string, value: string | number): string =>
    t("studioKit.summary.labelValue", { defaultValue: "{label} {value}", label, value });
  const onOff = (on: boolean): string =>
    on ? t("recommended.on", { defaultValue: "On" }) : t("recommended.off", { defaultValue: "Off" });
  const expertSummary = summaryLine(
    [
      showSampler && imageSampler !== "default" && labelValue(t("image.sampler", { defaultValue: "Sampler" }), samplerLabelFor(imageSampler)),
      showDiffusionCache && imageCacheStrategy !== "none"
        && labelValue(
          t("image.diffusionCache", { defaultValue: "Diffusion cache" }),
          imageCacheRelL1Thresh != null
            ? t("recommended.cacheValue", {
                defaultValue: "{name}, threshold {threshold}",
                name: cacheStrategyLabelFor(imageCacheStrategy),
                threshold: imageCacheRelL1Thresh,
              })
            : cacheStrategyLabelFor(imageCacheStrategy),
        ),
      showCfgDecay && imageCfgDecay && labelValue(t("imageStudio.toggles.cfgDecay.label", { defaultValue: "CFG decay" }), onOff(true)),
      showPreviewVae && imagePreviewVae && labelValue(t("imageStudio.toggles.previewVae.label", { defaultValue: "Preview VAE" }), onOff(true)),
      showFp8 && imageFp8LayerwiseCasting
        && labelValue(t("imageStudio.toggles.fp8Layerwise.label", { defaultValue: "FP8 layerwise (CUDA Ada+)" }), onOff(true)),
      imageSteps !== defaultSteps && labelValue(t("imageStudio.fields.steps", { defaultValue: "Steps" }), imageSteps),
      acceptsGuidance && imageGuidance !== defaultGuidance
        && labelValue(t("imageStudio.fields.guidance", { defaultValue: "Guidance" }), imageGuidance),
    ],
    t("disclosure.defaults", { defaultValue: "Model defaults" }),
  );
  const optionsSummary = summaryLine([
    t("studioKit.summary.size", { defaultValue: "{width} × {height}", width: imageWidth, height: imageHeight }),
    labelValue(t("imageStudio.fields.images", { defaultValue: "Images" }), imageBatchSize),
    imageUseRandomSeed
      ? t("imageStudio.fields.randomSeed", { defaultValue: "Random seed" })
      : labelValue(t("imageStudio.fields.seed", { defaultValue: "Seed" }), imageSeedInput || "?"),
    imageNegativePrompt.trim().length > 0 && t("studioKit.summary.negativeSet", { defaultValue: "Negative prompt set" }),
    selectedImageVariant?.maxReferenceImages === 1 && imageReferences.length > 0
      && labelValue(t("inputImage.strength"), imageReferenceStrength.toFixed(2)),
  ]);

  // "N changed" and Reset on the two groups: what differs from what the Studio opens with for this model.
  const strengthShown = selectedImageVariant?.maxReferenceImages === 1 && imageReferences.length > 0;
  const customSize = !isPresetSize(imageWidth, imageHeight);
  const optionsChanged = [
    imageBatchSize !== 1,
    !imageUseRandomSeed,
    imageNegativePrompt.trim().length > 0,
    strengthShown && imageReferenceStrength !== DEFAULT_REFERENCE_STRENGTH,
    customSize,
  ].filter(Boolean).length;
  const resetOptions = () => {
    onImageBatchSizeChange(1);
    onImageUseRandomSeedChange(true);
    onImageNegativePromptChange("");
    if (strengthShown) onImageReferenceStrengthChange(DEFAULT_REFERENCE_STRENGTH);
    if (customSize) {
      const aspect = activeImageAspect ?? IMAGE_ASPECTS[0];
      const near = sizeForPixels(aspect, (activeImageMegapixels?.mp ?? 1) * 1_000_000);
      const size = fitsLimit(near, imageSizeLimit) ? near : sizeForPixels(aspect, 1_000_000);
      setSize(size.width, size.height);
    }
  };
  const expertChanged = [
    showSampler && imageSampler !== "default",
    showDiffusionCache && imageCacheStrategy !== "none",
    showCfgDecay && imageCfgDecay,
    showPreviewVae && imagePreviewVae,
    showFp8 && imageFp8LayerwiseCasting,
    imageSteps !== defaultSteps,
    acceptsGuidance && imageGuidance !== defaultGuidance,
  ].filter(Boolean).length;
  const resetExpert = () => {
    if (showSampler) onImageSamplerChange("default" as ImageSamplerId);
    if (showDiffusionCache) {
      onImageCacheStrategyChange("none");
      onImageCacheRelL1ThreshChange(null);
    }
    if (showCfgDecay) onImageCfgDecayChange(false);
    if (showPreviewVae) onImagePreviewVaeChange(false);
    if (showFp8) onImageFp8LayerwiseCastingChange(false);
    onImageStepsChange(defaultSteps);
    if (acceptsGuidance) onImageGuidanceChange(defaultGuidance);
  };

  return {
    recommendationAppliers,
    estimateRows,
    estimateBasis,
    expertSummary,
    optionsSummary,
    optionsChanged,
    resetOptions,
    expertChanged,
    resetExpert,
  };
}
