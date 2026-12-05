/**
 * Image Studio (D0173 to D0175): the form on the left (model with one status line, prompt, shape, size,
 * quality, then "More options" and "Expert" closed with a summary), the cost strip with Generate pinned under
 * it, and the result on the right. This file derives the state; the parts live in the ImageStudio* siblings.
 */
import { RunningElsewhere } from "../../components/RunningElsewhere";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { useBusyAdvice } from "../../hooks/useBusyAdvice";
import { MfluxEngineBanner } from "../../components/MfluxEngineBanner";
import { MediaStudioBoosters } from "../../components/MediaStudioBoosters";
import { ActionMenu, type ActionMenuItem } from "../../components/ActionMenu";
import { Disclosure } from "../../components/Disclosure";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { RunEstimateStrip } from "../../components/RunEstimateStrip";
import { StudioShell } from "../../components/StudioShell";
import { StudioStatusLine } from "../../components/studio/StudioStatusLine";
import { cautionCoveredByFit, readVariantFit } from "../../components/models/fit";
import { variantSeconds } from "../../utils/timeEstimate";
import { runEstimateBasis, summaryLine } from "../../components/studioSummary";
import { imageMenuItems } from "./imageMenu";
import { NO_ACK, ackKey, dangerBlocked, isAcked, type DangerAck } from "../../components/studioGating";
import {
  DEFAULT_MAX_SIDE,
  DEFAULT_MIN_SIDE,
  clampStudioSide,
  fitStudioSize,
  recommendationRows,
  type RecommendationAppliers,
  type RecommendationCurrent,
} from "../../components/recommendedSettings";
import { ImageStudioRuntimeBanner } from "./ImageStudioRuntimeBanner";
import { ImageStudioDownloadCallout } from "./ImageStudioDownloadCallout";
import { ImageStudioSafetyCallout } from "./ImageStudioSafetyCallout";
import { ImageStudioShape } from "./ImageStudioShape";
import { ImageStudioMoreOptions } from "./ImageStudioMoreOptions";
import { ImageStudioExpert } from "./ImageStudioExpert";
import { ImageStudioRecommended } from "./ImageStudioRecommended";
import { ImageStudioResults } from "./ImageStudioResults";
import { isPresetSize, offerSizes, splitSizeOffers } from "./imageStudioSizes";
import "./imageStudio.css";
import type { ImageCacheStrategyId, ImageQualityPreset, ImageSamplerId } from "../../types";
import { sizeLabel, imageDownloadRepo } from "../../utils";
import {
  hasNvidiaGpu,
  imageOrVideoVariantPlatformGate,
  isVariantCompatibleWithHost,
} from "../../utils/platform";
import { assessImageGenerationSafety, imageVariantSizeForMemoryEstimate } from "../../utils/images";
import {
  IMAGE_QUALITY_PRESETS,
  IMAGE_SAMPLERS,
  IMAGE_CACHE_STRATEGY_DEFAULT_THRESH,
  imageCacheStrategiesForRepo,
  isFlowMatchingRepo,
  isUnetImageRepo,
} from "../../constants";
import { IMAGE_ASPECTS, fitsLimit, nearestAspect, nearestMegapixels, sizeForPixels } from "../../utils/sizePresets";
import { InputImagePicker } from "../../components/InputImagePicker";
import { modelsPageRequest } from "../../constants/tabRedirects";

/** The start-image strength the Studio opens with (`useImageState`); Reset puts it back. */
const DEFAULT_REFERENCE_STRENGTH = 0.4;

import type { ImageStudioTabProps } from "./imageStudioProps";

export type { ImageStudioTabProps };

export function ImageStudioTab({
  imageCatalog,
  selectedImageModelId,
  onSelectedImageModelIdChange,
  selectedImageVariant,
  selectedImageFamily,
  selectedImageLoaded,
  selectedImageWillLoadOnGenerate,
  imageRuntimeLoadedDifferentModel,
  loadedImageVariant,
  imageRuntimeStatus,
  tauriBackend,
  busy,
  busyAction,
  imageBusy,
  imageBusyLabel,
  backendOnline,
  nativeBackends,
  activeImageDownloads,
  imagePrompt,
  onImagePromptChange,
  imageNegativePrompt,
  imageReferences,
  onImageReferencesChange,
  imageReferenceStrength,
  onImageReferenceStrengthChange,
  onImageNegativePromptChange,
  imageQualityPreset,
  imageRatioId,
  imageWidth,
  onImageWidthChange,
  imageHeight,
  onImageHeightChange,
  imageSteps,
  onImageStepsChange,
  imageGuidance,
  onImageGuidanceChange,
  imageBatchSize,
  onImageBatchSizeChange,
  imageUseRandomSeed,
  onImageUseRandomSeedChange,
  imageSeedInput,
  onImageSeedInputChange,
  imageOutputs,
  recentImageOutputs,
  onActiveTabChange,
  onOpenImageStudio,
  onOpenImageGallery,
  onSubmitImageGeneration,
  onApplyImageRatioPreset,
  onApplyImageQuality,
  imageDraftMode,
  onImageDraftModeChange,
  imageSampler,
  onImageSamplerChange,
  imageCacheStrategy,
  onImageCacheStrategyChange,
  imageCacheRelL1Thresh,
  onImageCacheRelL1ThreshChange,
  imageCfgDecay,
  onImageCfgDecayChange,
  imagePreviewVae,
  onImagePreviewVaeChange,
  imageFp8LayerwiseCasting,
  onImageFp8LayerwiseCastingChange,
  isAppleSiliconHost,
  hostSystem,
  onPreloadImageModel,
  onUnloadImageModel,
  onInstallImageRuntime,
  onInstallCudaTorch,
  installingCudaTorch,
  cudaTorchResult,
  gpuBundleJob,
  onImageDownload,
  onCancelImageDownload,
  onDeleteImageDownload,
  onOpenExternalUrl,
  onRestartServer,
  onUseSameImageSettings,
  onVaryImageSeed,
  onRevealPath,
  onDeleteImageArtifact,
  residentChatModelGb,
}: ImageStudioTabProps) {
  const { t } = useTranslation("studio");
  const [installingImageRuntime, setInstallingImageRuntime] = useState(false);
  // Per-configuration acknowledgement that unlocks Generate when the image
  // safety heuristic flags a danger-level run. Image OOMs on MPS are less
  // catastrophic than video (the sidecar may just die rather than kernel-
  // panic the Mac), but FLUX dev at 2K on a 32 GB Mac is still a reliable
  // way to nuke the backend — worth a conscious "I know what I'm doing"
  // step. Resets whenever variant / width / height change.
  const [dangerAck, setDangerAck] = useState<DangerAck>(NO_ACK);
  const dangerKey = ackKey([selectedImageVariant?.id, imageWidth, imageHeight]);
  const dangerOverrideAck = isAcked(dangerAck, dangerKey);

  async function handleInstallImageRuntime() {
    if (installingImageRuntime) return;
    setInstallingImageRuntime(true);
    try {
      const result = await onInstallImageRuntime();
      if (result.ok && result.output.toLowerCase().includes("restart")) {
        onRestartServer();
      }
    } finally {
      setInstallingImageRuntime(false);
    }
  }

  // Only offer models that are actually downloaded in the picker. The
  // Image Studio is the "generate right now" surface — a user selecting an
  // unavailable model here would hit a download-required callout and be
  // bounced to Discover anyway. Families that end up with zero installed
  // variants disappear entirely.
  const installedCatalog = useMemo(() => {
    return imageCatalog
      .map((family) => ({
        ...family,
        variants: family.variants.filter((variant) => {
          if (!variant.availableLocally) return false;
          // FU-056: hide platform-incompatible variants entirely so
          // macOS users don't see Nunchaku INT4 (CUDA) etc. and
          // Win/Linux users don't see mflux (MLX) / sd.cpp MLX-only
          // entries they can never load.
          if (
            !isVariantCompatibleWithHost(
              imageOrVideoVariantPlatformGate(variant),
              hostSystem,
            )
          ) {
            return false;
          }
          return true;
        }),
      }))
      .filter((family) => family.variants.length > 0);
  }, [imageCatalog, hostSystem]);

  // The status comes from the diffusers runtime; mflux and stable-diffusion.cpp variants run elsewhere.
  const variantEngine = selectedImageVariant?.engine ?? null;
  const bannerRuntimeStatus: typeof imageRuntimeStatus =
    variantEngine === "mflux" || variantEngine === "sdcpp"
      ? {
          ...imageRuntimeStatus,
          activeEngine: variantEngine === "mflux" ? "mflux" : "stable-diffusion.cpp",
          device: variantEngine === "mflux" ? "mlx" : imageRuntimeStatus.device,
          expectedDevice: variantEngine === "mflux" ? "mlx" : imageRuntimeStatus.expectedDevice,
        }
      : imageRuntimeStatus;
  const hasInstalledImageModels = installedCatalog.length > 0;

  // If the currently-selected model is no longer in the installed list
  // (e.g. the user just deleted it, or the default picked an uninstalled
  // variant), fall back to the first installed one so the dropdown stays
  // in sync with what's on disk.
  useEffect(() => {
    if (!hasInstalledImageModels) return;
    const stillInstalled = installedCatalog.some((family) =>
      family.variants.some((variant) => variant.id === selectedImageModelId),
    );
    if (!stillInstalled) {
      const firstInstalled = installedCatalog[0].variants[0];
      if (firstInstalled) {
        onSelectedImageModelIdChange(firstInstalled.id);
      }
    }
  }, [installedCatalog, hasInstalledImageModels, selectedImageModelId, onSelectedImageModelIdChange]);

  const selectedQuality =
    IMAGE_QUALITY_PRESETS.find((preset) => preset.id === imageQualityPreset) ?? IMAGE_QUALITY_PRESETS[1];
  // What the Studio opens with for this model: a distilled row's own steps and guidance (FU-472), else the tier's.
  const ownSteps = typeof selectedImageVariant?.defaultSteps === "number" && selectedImageVariant.defaultSteps > 0
    ? selectedImageVariant.defaultSteps
    : null;
  const defaultSteps = ownSteps ?? selectedQuality.steps;
  const defaultGuidance =
    ownSteps !== null && typeof selectedImageVariant?.cfgOverride === "number" && Number.isFinite(selectedImageVariant.cfgOverride)
      ? selectedImageVariant.cfgOverride
      : selectedQuality.guidance;
  // CUDA-only controls need an NVIDIA GPU: hidden on a Mac and on a PC without one.
  const showCudaControls = hostSystem ? hasNvidiaGpu(hostSystem) : !isAppleSiliconHost;
  const selectedImageDownload = selectedImageVariant ? activeImageDownloads[imageDownloadRepo(selectedImageVariant)] : undefined;
  const selectedImageDownloadComplete = selectedImageDownload?.state === "completed";

  // Safety estimate for the chosen model × resolution against the active
  // device's memory budget. Surfaces BEFORE the user clicks Generate so
  // FLUX-dev-on-32GB-MPS and similar detonations are caught pre-flight
  // instead of killing the sidecar mid-generate. Same pattern as the
  // video-safety heuristic — see assessImageGenerationSafety docs for the
  // calibration points.
  const safetyInput = useMemo(
    () => ({
      device: imageRuntimeStatus.device ?? imageRuntimeStatus.expectedDevice,
      deviceMemoryGb: imageRuntimeStatus.deviceMemoryGb,
      baseModelFootprintGb: selectedImageVariant
        ? imageVariantSizeForMemoryEstimate(selectedImageVariant)
        : undefined,
      runtimeFootprintGb: selectedImageVariant?.runtimeFootprintGb,
      runtimeFootprintMpsGb: selectedImageVariant?.runtimeFootprintMpsGb,
      runtimeFootprintCudaGb: selectedImageVariant?.runtimeFootprintCudaGb,
      runtimeFootprintCpuGb: selectedImageVariant?.runtimeFootprintCpuGb,
      repo: selectedImageVariant?.repo,
      ggufFile: selectedImageVariant?.ggufFile,
      engine: selectedImageVariant?.engine,
      otherResidentGb: residentChatModelGb,
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      residentChatModelGb,
      imageRuntimeStatus.device,
      imageRuntimeStatus.expectedDevice,
      imageRuntimeStatus.deviceMemoryGb,
      selectedImageVariant?.repo,
      selectedImageVariant?.ggufFile,
      selectedImageVariant?.engine,
      selectedImageVariant?.sizeGb,
      selectedImageVariant?.coreWeightsGb,
      selectedImageVariant?.onDiskGb,
      selectedImageVariant?.repoSizeGb,
      selectedImageVariant?.runtimeFootprintGb,
      selectedImageVariant?.runtimeFootprintMpsGb,
      selectedImageVariant?.runtimeFootprintCudaGb,
      selectedImageVariant?.runtimeFootprintCpuGb,
    ],
  );
  const imageSafety = useMemo(
    () => assessImageGenerationSafety({ ...safetyInput, width: imageWidth, height: imageHeight }),
    [safetyInput, imageWidth, imageHeight],
  );

  // FU-015: image cache strategy filter. Match the video-side gating —
  // hide TeaCache for non-FLUX DiTs (calibrated forward exists for
  // FLUX only) and hide both strategies entirely for UNet pipelines
  // (SDXL / SD1.5 / SD2 — no .transformer attribute to attach to).
  // Auto-reset to "none" if the user previously picked something
  // that no longer applies after switching variants.
  const selectedImageRepo = selectedImageVariant?.repo ?? "";
  const isUnetVariant = isUnetImageRepo(selectedImageRepo);
  const availableImageCacheStrategies = useMemo(
    () => imageCacheStrategiesForRepo(selectedImageRepo),
    [selectedImageRepo],
  );
  useEffect(() => {
    const allowedIds = new Set(availableImageCacheStrategies.map((s) => s.id));
    if (!allowedIds.has(imageCacheStrategy)) {
      onImageCacheStrategyChange("none");
    }
  }, [availableImageCacheStrategies, imageCacheStrategy, onImageCacheStrategyChange]);

  // mflux and stable-diffusion.cpp run their own samplers outside diffusers: the sampler,
  // diffusion cache, CFG decay, preview VAE and FP8 casting do nothing there, so the
  // Studio does not offer them (the recommendations never include them either).
  const externalImageEngine = variantEngine === "mflux" || variantEngine === "sdcpp";
  const showSampler = Boolean(selectedImageVariant) && !externalImageEngine && !isFlowMatchingRepo(selectedImageRepo);
  const showDiffusionCache = Boolean(selectedImageVariant) && !externalImageEngine && !isUnetVariant;
  const acceptsGuidance = selectedImageVariant?.acceptsGuidance !== false;
  // CFG decay changes the guidance over the run: nothing to decay on a row without guidance (FLUX 3 Klein, FU-472).
  const showCfgDecay = Boolean(selectedImageVariant) && !externalImageEngine && acceptsGuidance && isFlowMatchingRepo(selectedImageRepo);
  const showPreviewVae = !externalImageEngine;
  const showFp8 = showCudaControls && !externalImageEngine;

  // Per-model size limits (``maxSide`` from the catalog; 4096 when the backend sends none).
  const imageMaxSide = selectedImageVariant?.maxSide && selectedImageVariant.maxSide > 0
    ? selectedImageVariant.maxSide
    : DEFAULT_MAX_SIDE;
  const imageMinSide = Math.max(DEFAULT_MIN_SIDE, selectedImageVariant?.minSide ?? DEFAULT_MIN_SIDE);
  const imageSizeLimit = { maxSide: imageMaxSide, maxPixels: selectedImageVariant?.maxPixels ?? null, minSide: imageMinSide };
  // Why a size button is off: a size under the model's smallest side used to say "Above this model's size limit".
  const sizeOffReason = (size: { width: number; height: number }) =>
    Math.min(size.width, size.height) < imageMinSide
      ? t("sizePresets.underLimit", { min: imageMinSide, defaultValue: "Below this model's smallest size ({min} px)." })
      : t("sizePresets.overLimit");
  const activeImageAspect = nearestAspect(imageWidth, imageHeight, IMAGE_ASPECTS);
  const activeImageMegapixels = nearestMegapixels(imageWidth, imageHeight);
  useEffect(() => {
    const fitted = fitStudioSize(imageWidth, imageHeight, { maxSide: imageMaxSide });
    if (fitted.width !== imageWidth) onImageWidthChange(fitted.width);
    if (fitted.height !== imageHeight) onImageHeightChange(fitted.height);
  }, [imageMaxSide, imageWidth, imageHeight, onImageWidthChange, onImageHeightChange]);

  // "Recommended for this machine": the panel applies through the same setters as the
  // controls below, and only for settings this variant shows.
  const recommendationAppliers = useMemo<RecommendationAppliers>(() => {
    const allowedCache = new Set(availableImageCacheStrategies.map((strategy) => strategy.id as string));
    return {
      steps: onImageStepsChange,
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
    availableImageCacheStrategies, acceptsGuidance, imageMaxSide, imageMinSide, showSampler,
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

  function handleApplySafeImageSettings() {
    const suggestion = imageSafety.suggestion;
    if (!suggestion) return;
    onImageWidthChange(suggestion.width);
    onImageHeightChange(suggestion.height);
  }

  // One verdict per row (FU-472): a caution the Models page's fit verdict already covers is not repeated here.
  const imageRiskShown =
    imageSafety.riskLevel === "caution"
    && cautionCoveredByFit(
      readVariantFit(selectedImageVariant),
      { width: imageWidth, height: imageHeight },
      { recommendedResolution: selectedImageVariant?.recommendedResolution },
    )
      ? "safe"
      : imageSafety.riskLevel;
  const imageGenerateBlockedByDanger = dangerBlocked(imageSafety.riskLevel, dangerOverrideAck);
  // No real model or runtime: Generate stays off and says why, as in Video Studio (the backend refuses too).
  const imageNotReadyReason: string | null = !selectedImageVariant || imageBusy
    ? null
    : !(selectedImageVariant.availableLocally || selectedImageDownloadComplete)
      ? t("imageStudio.disabled.notInstalled", {
          defaultValue: "{name} is not installed locally yet. Download it from Images > Models.",
          name: selectedImageVariant.name,
        })
      : variantEngine !== "mflux" && variantEngine !== "sdcpp" && !imageRuntimeStatus.realGenerationAvailable
        ? (imageRuntimeStatus.message || t("imageStudio.disabled.runtimeNotReady", { defaultValue: "Image runtime is not ready." }))
        : null;
  const imageGenerateDisabled =
    imageBusy || !selectedImageVariant || imageGenerateBlockedByDanger || imageNotReadyReason !== null;
  const imageGenerateTitle = imageNotReadyReason
    ? imageNotReadyReason
    : imageGenerateBlockedByDanger
    ? t("imageStudio.generateTitle.dangerBlocked", {
        defaultValue: "Danger-level configuration — tick the acknowledgement in the run estimate to proceed.",
      })
    : imageBusy
      ? t("imageStudio.generateTitle.generating", { defaultValue: "Generating..." })
      : !selectedImageVariant
        ? t("imageStudio.generateTitle.selectModel", { defaultValue: "Select a model first." })
        : t("imageStudio.generateTitle.ready", { defaultValue: "Generate this image." });

  // Localized aspect-ratio + quality preset labels. Static config arrays
  // in src/constants/image.ts stay english-only (shared with non-React
  // call sites); we resolve the visible label here so the studio renders
  // the user's chosen locale.
  const qualityLabelFor = (id: string): string =>
    t(`imageStudio.quality.${id}.label`, {
      defaultValue:
        IMAGE_QUALITY_PRESETS.find((p) => p.id === id)?.label ?? id,
    });
  const qualityHintFor = (id: string): string =>
    t(`imageStudio.quality.${id}.hint`, {
      defaultValue:
        IMAGE_QUALITY_PRESETS.find((p) => p.id === id)?.hint ?? "",
    });
  const samplerLabelFor = (id: string): string =>
    t(`imageStudio.samplers.${id}.label`, {
      defaultValue:
        IMAGE_SAMPLERS.find((s) => s.id === id)?.label ?? id,
    });
  const samplerHintFor = (id: string): string =>
    t(`imageStudio.samplers.${id}.hint`, {
      defaultValue:
        IMAGE_SAMPLERS.find((s) => s.id === id)?.hint ?? "",
    });
  const cacheStrategyLabelFor = (id: string): string =>
    t(`imageStudio.cacheStrategies.${id}.label`, {
      defaultValue:
        availableImageCacheStrategies.find((s) => s.id === id)?.label ?? id,
    });
  const cacheStrategyHintFor = (id: string): string =>
    t(`imageStudio.cacheStrategies.${id}.hint`, {
      defaultValue:
        availableImageCacheStrategies.find((s) => s.id === id)?.hint ?? "",
    });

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

  // The less-used model actions live in one menu (the header keeps Models and Gallery).
  const imageMenuDisabled = imageBusy || busy || !backendOnline;
  const headerMenuItems: ActionMenuItem[] = imageMenuItems(
    t as unknown as (key: string, options: Record<string, unknown>) => string,
    {
      selected: selectedImageVariant,
      loadedVariant: loadedImageVariant,
      selectedLoaded: selectedImageLoaded,
      realGenerationAvailable: bannerRuntimeStatus.realGenerationAvailable,
      menuDisabled: imageMenuDisabled,
    },
    { openLink: onOpenExternalUrl, preload: onPreloadImageModel, unload: onUnloadImageModel },
  );

  const busyAdvice = useBusyAdvice(selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.estimatedPeakGb : null);

  const setSize = (width: number, height: number) => {
    onImageWidthChange(width);
    onImageHeightChange(height);
  };
  // First-row sizes (D0174): a megapixel step is offered when the model allows it and the memory check does
  // not put it at danger level. The others move under More options, where the same check answers a pick.
  const sizeOffers = offerSizes(
    activeImageAspect ?? IMAGE_ASPECTS[0],
    imageSizeLimit,
    (size) => Boolean(selectedImageVariant) && assessImageGenerationSafety({ ...safetyInput, ...size }).riskLevel === "danger",
  );
  const sizeSplit = splitSizeOffers(sizeOffers, { width: imageWidth, height: imageHeight });
  const largerSizes = sizeSplit.larger;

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

  // One status line under the model (D0173). The engine banner sits behind its Details, unless it has
  // something to act on (no runtime, a CPU-only torch, a restart to finish an install): then it stays in view.
  const runtimeNeedsAttention =
    (!bannerRuntimeStatus.realGenerationAvailable && !externalImageEngine)
    || Boolean(bannerRuntimeStatus.torchInstallWarning)
    || Boolean(cudaTorchResult?.ok && cudaTorchResult.requiresRestart);
  const runtimeBanner = (
    <ImageStudioRuntimeBanner
      hostSystem={hostSystem}
      imageRuntimeStatus={bannerRuntimeStatus}
      selectedImageVariant={selectedImageVariant}
      selectedImageLoaded={selectedImageLoaded}
      selectedImageWillLoadOnGenerate={selectedImageWillLoadOnGenerate}
      imageRuntimeLoadedDifferentModel={imageRuntimeLoadedDifferentModel}
      loadedImageVariant={loadedImageVariant}
      busy={busy}
      busyAction={busyAction}
      imageBusy={imageBusy}
      backendOnline={backendOnline}
      onRestartServer={onRestartServer}
      onInstallCudaTorch={onInstallCudaTorch}
      installingCudaTorch={installingCudaTorch}
      cudaTorchResult={cudaTorchResult}
      installingImageRuntime={installingImageRuntime}
      gpuBundleJob={gpuBundleJob}
      onInstallImageRuntime={() => void handleInstallImageRuntime()}
      nativeBackends={nativeBackends}
      hideBoosters
    />
  );
  const onDisk = Boolean(selectedImageVariant?.availableLocally) || selectedImageDownloadComplete;
  const statusLabel = imageBusy && selectedImageWillLoadOnGenerate
    ? t("imageStudio.badges.loadingIntoMemory", { defaultValue: "Loading Into Memory" })
    : !selectedImageVariant?.availableLocally && selectedImageDownloadComplete
      ? t("imageStudio.badges.downloaded", { defaultValue: "Downloaded" })
      : undefined;

  return (
    <>
      <PageHeaderActions>
        <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("image"))}>
          {t("studioKit.models", { defaultValue: "Models" })}
        </button>
        <button className="secondary-button" type="button" onClick={() => onOpenImageGallery()}>
          {t("imageStudio.actions.gallery", { defaultValue: "Gallery" })}
        </button>
        {headerMenuItems.length > 0 ? (
          <ActionMenu label={t("studioKit.moreActions", { defaultValue: "More actions" })} items={headerMenuItems} />
        ) : null}
      </PageHeaderActions>
      <StudioShell
        studioId="image"
        layout="split"
        header={
          <div className="control-stack image-studio__model">
            <label>
              {t("image.modelLabel", { defaultValue: "Model" })}
              <select
                className="text-input"
                value={hasInstalledImageModels ? selectedImageModelId : ""}
                onChange={(event) => onSelectedImageModelIdChange(event.target.value)}
                disabled={!hasInstalledImageModels}
              >
                {hasInstalledImageModels ? (
                  installedCatalog.map((family) => (
                    <optgroup key={family.id} label={family.name}>
                      {family.variants.map((variant) => (
                        <option key={variant.id} value={variant.id}>
                          {variant.name}
                        </option>
                      ))}
                    </optgroup>
                  ))
                ) : (
                  <option value="">{t("image.noModelsOption", { defaultValue: "No models installed — download one from Images > Models" })}</option>
                )}
              </select>
            </label>
            {selectedImageVariant ? (
              <StudioStatusLine
                state={!onDisk ? "notInstalled" : selectedImageLoaded ? "ready" : "loadsOnFirstRun"}
                label={statusLabel}
                sizeGb={selectedImageVariant.sizeGb}
                details={
                  <>
                    <p className="muted-text image-studio__details-line">
                      {`${selectedImageVariant.name} / ${selectedImageVariant.runtimeLabel || selectedImageVariant.runtime} / ${imageOutputs.length} ${t("image.savedOutputsLabel", { defaultValue: "saved outputs" })}`}
                    </p>
                    <div className="chip-row">
                      <span className="badge muted">{selectedImageFamily?.name ?? selectedImageVariant.provider}</span>
                      <span className="badge muted">{selectedImageVariant.recommendedResolution}</span>
                      <span className="badge muted">{sizeLabel(selectedImageVariant.sizeGb)}</span>
                      {selectedImageVariant.availableLocally ? <span className="badge success">{t("imageStudio.badges.installed", { defaultValue: "Installed" })}</span> : null}
                      {selectedImageLoaded ? <span className="badge success">{t("imageStudio.badges.loadedInMemory", { defaultValue: "Loaded In Memory" })}</span> : null}
                      {selectedImageWillLoadOnGenerate ? <span className="badge subtle">{t("imageStudio.badges.loadsOnFirstGenerate", { defaultValue: "Loads On First Generate" })}</span> : null}
                    </div>
                    {runtimeNeedsAttention ? null : runtimeBanner}
                  </>
                }
              />
            ) : null}
            <MfluxEngineBanner
              modelNeedsMflux={Boolean(selectedImageVariant?.runtime?.toLowerCase().includes("mflux"))}
            />
            {runtimeNeedsAttention || !selectedImageVariant ? runtimeBanner : null}
          </div>
        }
        inputs={
          <div className="control-stack">
            <RunningElsewhere kind="image" ownRunActive={imageBusy} />

            {!hasInstalledImageModels ? (
              <div className="callout image-callout">
                <p>
                  {t("imageStudio.noModelsCallout.message", {
                    defaultValue:
                      "You don't have any image models downloaded yet. Head to Images > Models to browse and install one, then come back here to generate.",
                  })}
                </p>
                <div className="button-row">
                  <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("image", "available"))}>
                    {t("imageStudio.noModelsCallout.openDiscover", { defaultValue: "Open Image Models" })}
                  </button>
                </div>
              </div>
            ) : null}

            {selectedImageVariant && !selectedImageVariant.availableLocally ? (
              <ImageStudioDownloadCallout
                selectedImageVariant={selectedImageVariant}
                selectedImageDownload={selectedImageDownload}
                onImageDownload={onImageDownload}
                onCancelImageDownload={onCancelImageDownload}
                onDeleteImageDownload={onDeleteImageDownload}
                onOpenExternalUrl={onOpenExternalUrl}
                onOpenSettings={() => onActiveTabChange("settings")}
              />
            ) : null}

            <label>
              <span className="prompt-label-row">
                {t("imageStudio.prompt.label", { defaultValue: "Prompt" })}
              </span>
              <textarea
                className="text-input prompt-area"
                rows={5}
                placeholder={t("imageStudio.prompt.placeholder", {
                  defaultValue:
                    "Moody cinematic alleyway after rain, neon reflections, 35mm photo, shallow depth of field",
                })}
                value={imagePrompt}
                onChange={(event) => onImagePromptChange(event.target.value)}
              />
            </label>

            {(selectedImageVariant?.maxReferenceImages ?? 0) > 0 ? (
              <InputImagePicker
                label={t(
                  (selectedImageVariant?.maxReferenceImages ?? 0) > 1 ? "inputImage.referenceLabelMany" : "inputImage.referenceLabel",
                )}
                hint={t(
                  (selectedImageVariant?.maxReferenceImages ?? 0) > 1 ? "inputImage.referenceHintMany" : "inputImage.referenceHintOne",
                  { max: selectedImageVariant?.maxReferenceImages ?? 1 },
                )}
                images={imageReferences}
                max={selectedImageVariant?.maxReferenceImages ?? 1}
                onChange={onImageReferencesChange}
                gallery={imageOutputs}
                disabled={imageBusy}
              />
            ) : null}
          </div>
        }
        presets={
          <div className="control-stack image-studio__presets">
            <ImageStudioShape
              imageWidth={imageWidth}
              imageHeight={imageHeight}
              onSizeChange={setSize}
              sizeLimit={imageSizeLimit}
              sizeOffers={sizeOffers}
              sizeOffReason={sizeOffReason}
              qualityId={selectedQuality.id}
              onApplyImageQuality={onApplyImageQuality}
              qualityLabelFor={qualityLabelFor}
              qualityHintFor={qualityHintFor}
              imageDraftMode={imageDraftMode}
              onImageDraftModeChange={onImageDraftModeChange}
            />

            {selectedImageVariant?.maxPixels
              && Number.isFinite(imageWidth) && Number.isFinite(imageHeight)
              && imageWidth * imageHeight > selectedImageVariant.maxPixels ? (
              <p className="muted-text" role="note">
                {t("imageStudio.fields.maxPixelsNote", {
                  defaultValue:
                    "{name} renders at most {megapixels} megapixels; this size is reduced to fit, keeping its shape.",
                  name: selectedImageVariant.name,
                  megapixels: (selectedImageVariant.maxPixels / 1_000_000).toFixed(1),
                })}
              </p>
            ) : null}

            {/* Shown for caution and danger; only danger holds Generate, until the box in the run estimate is ticked. */}
            {imageRiskShown !== "safe" && selectedImageVariant ? (
              <ImageStudioSafetyCallout
                imageSafety={imageSafety}
                imageBusy={imageBusy}
                onApplySafe={handleApplySafeImageSettings}
                onBrowseSmaller={() => onActiveTabChange(modelsPageRequest("image", "available"))}
              />
            ) : null}
          </div>
        }
        options={
          <Disclosure
            id="options"
            title={t("imageStudio.moreOptions", { defaultValue: "More options" })}
            summary={optionsSummary}
            changed={optionsChanged}
            onReset={resetOptions}
          >
            <div className="control-stack">
              <ImageStudioMoreOptions
                selectedImageVariant={selectedImageVariant}
                imageBusy={imageBusy}
                imageNegativePrompt={imageNegativePrompt}
                onImageNegativePromptChange={onImageNegativePromptChange}
                imageReferences={imageReferences}
                imageReferenceStrength={imageReferenceStrength}
                onImageReferenceStrengthChange={onImageReferenceStrengthChange}
                imageMinSide={imageMinSide}
                imageMaxSide={imageMaxSide}
                imageWidth={imageWidth}
                onImageWidthChange={onImageWidthChange}
                imageHeight={imageHeight}
                onImageHeightChange={onImageHeightChange}
                imageBatchSize={imageBatchSize}
                onImageBatchSizeChange={onImageBatchSizeChange}
                imageUseRandomSeed={imageUseRandomSeed}
                onImageUseRandomSeedChange={onImageUseRandomSeedChange}
                imageSeedInput={imageSeedInput}
                onImageSeedInputChange={onImageSeedInputChange}
                largerSizes={
                  largerSizes.length > 0 ? (
                    <div className="control-stack" data-group="larger-sizes">
                      <span className="eyebrow">
                        {t("imageStudio.sizes.largerTitle", { defaultValue: "Larger sizes (more memory than this computer has)" })}
                      </span>
                      <div className="image-studio__segments">
                        {largerSizes.map((offer) => (
                          <button
                            key={offer.id}
                            className={sizeSplit.activeId === offer.id ? "segment active" : "segment"}
                            type="button"
                            aria-pressed={sizeSplit.activeId === offer.id}
                            data-size={offer.id}
                            title={`${offer.width} x ${offer.height}`}
                            onClick={() => setSize(offer.width, offer.height)}
                          >
                            {offer.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : null
                }
              />
            </div>
          </Disclosure>
        }
        expert={
          <Disclosure
            id="expert"
            title={t("disclosure.expert", { defaultValue: "Expert" })}
            summary={expertSummary}
            changed={expertChanged}
            onReset={resetExpert}
          >
            <div className="control-stack">
              <ImageStudioExpert
                recommended={
                  selectedImageVariant?.availableLocally ? (
                    <ImageStudioRecommended
                      recommendation={selectedImageVariant.recommendedSettings}
                      rows={estimateRows}
                      appliers={recommendationAppliers}
                      labelFor={(kind, id) =>
                        kind === "sampler" ? samplerLabelFor(id) : kind === "cacheStrategy" ? cacheStrategyLabelFor(id) : qualityLabelFor(id)
                      }
                      disabled={imageBusy}
                    />
                  ) : null
                }
                boosters={
                  imageRuntimeStatus.realGenerationAvailable ? (
                    <MediaStudioBoosters selectedVariant={selectedImageVariant} nativeBackends={nativeBackends} hostSystem={hostSystem} />
                  ) : null
                }
                imageSteps={imageSteps}
                onImageStepsChange={onImageStepsChange}
                acceptsGuidance={acceptsGuidance}
                imageGuidance={imageGuidance}
                onImageGuidanceChange={onImageGuidanceChange}
                showSampler={showSampler}
                imageSampler={imageSampler}
                onImageSamplerChange={onImageSamplerChange}
                samplerLabelFor={samplerLabelFor}
                samplerHintFor={samplerHintFor}
                showDiffusionCache={showDiffusionCache}
                availableImageCacheStrategies={availableImageCacheStrategies}
                imageCacheStrategy={imageCacheStrategy}
                onImageCacheStrategyChange={onImageCacheStrategyChange}
                cacheStrategyLabelFor={cacheStrategyLabelFor}
                cacheStrategyHintFor={cacheStrategyHintFor}
                imageCacheRelL1Thresh={imageCacheRelL1Thresh}
                onImageCacheRelL1ThreshChange={onImageCacheRelL1ThreshChange}
                showCfgDecay={showCfgDecay}
                imageCfgDecay={imageCfgDecay}
                onImageCfgDecayChange={onImageCfgDecayChange}
                showPreviewVae={showPreviewVae}
                imagePreviewVae={imagePreviewVae}
                onImagePreviewVaeChange={onImagePreviewVaeChange}
                showFp8={showFp8}
                imageFp8LayerwiseCasting={imageFp8LayerwiseCasting}
                onImageFp8LayerwiseCastingChange={onImageFp8LayerwiseCastingChange}
              />
            </div>
          </Disclosure>
        }
        estimate={
          <>
            <RunEstimateStrip
              hideUnknown
              seconds={variantSeconds(selectedImageVariant, "image", { width: imageWidth, height: imageHeight, steps: imageSteps })}
              peakGb={selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.estimatedPeakGb : null}
              totalGb={selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.deviceMemoryGb : null}
              diskMb={null}
              basis={estimateBasis}
              risk={selectedImageVariant ? imageRiskShown : "safe"}
              busy={busyAdvice}
              ack={{ checked: dangerOverrideAck, onChange: (checked) => setDangerAck({ key: dangerKey, checked }) }}
              action={
                <button
                  className="primary-button"
                  type="button"
                  onClick={() => onSubmitImageGeneration()}
                  disabled={imageGenerateDisabled}
                  title={imageGenerateTitle}
                >
                  {imageBusy
                    ? t("image.generating", { defaultValue: "Generating..." })
                    : t("image.generate", { defaultValue: "Generate" })}
                </button>
              }
            />
            {imageBusyLabel ? (
              <p className="busy-indicator" role="status"><span className="busy-dot" />{imageBusyLabel}</p>
            ) : null}
            {imageNotReadyReason ? (
              <p className="muted-text image-studio__not-ready">{t("imageStudio.disabledHint", {
                defaultValue: "Generate disabled: {reason}",
                reason: imageNotReadyReason,
              })}</p>
            ) : null}
          </>
        }
        results={
          <ImageStudioResults
            recentImageOutputs={recentImageOutputs}
            imageCatalog={imageCatalog}
            imageBusy={imageBusy}
            onUseSameImageSettings={onUseSameImageSettings}
            onVaryImageSeed={onVaryImageSeed}
            onOpenExternalUrl={onOpenExternalUrl}
            onRevealPath={onRevealPath}
            onDeleteImageArtifact={onDeleteImageArtifact}
            onOpenImageGallery={() => onOpenImageGallery()}
            onOpenSettings={() => onActiveTabChange("settings")}
          />
        }
      />
    </>
  );
}
