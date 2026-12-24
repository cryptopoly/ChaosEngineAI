/**
 * What Image Studio derives from the chosen model and this computer: the installed models the picker offers, the
 * runtime status the banner shows, the defaults the Studio opens with, the memory check, which Expert controls
 * apply, and the model's size limits. Keeps the selection, the cache choice and the size inside what the model
 * allows.
 */
import { useEffect, useMemo } from "react";
import { DEFAULT_MAX_SIDE, DEFAULT_MIN_SIDE, fitStudioSize } from "../../components/recommendedSettings";
import { IMAGE_QUALITY_PRESETS, imageCacheStrategiesForRepo, isFlowMatchingRepo, isUnetImageRepo } from "../../constants";
import { imageDownloadFile, imageDownloadRepo, isOtherFile } from "../../utils";
import { imageStepPresets } from "../image/studioPresets";
import { assessImageGenerationSafety, defaultImageVariantFor, imageVariantSizeForMemoryEstimate } from "../../utils/images";
import { hasNvidiaGpu, imageOrVideoVariantPlatformGate, isVariantCompatibleWithHost } from "../../utils/platform";
import type { ImageStudioTabProps } from "./imageStudioProps";

type ModelProps = Pick<
  ImageStudioTabProps,
  | "imageCatalog"
  | "hostSystem"
  | "isAppleSiliconHost"
  | "selectedImageModelId"
  | "onSelectedImageModelIdChange"
  | "selectedImageVariant"
  | "imageRuntimeStatus"
  | "imageQualityPreset"
  | "activeImageDownloads"
  | "residentChatModelGb"
  | "residentChatModelCount"
  | "imageWidth"
  | "imageHeight"
  | "onImageWidthChange"
  | "onImageHeightChange"
  | "imageCacheStrategy"
  | "onImageCacheStrategyChange"
>;

export function useImageStudioModel({
  imageCatalog,
  hostSystem,
  isAppleSiliconHost,
  selectedImageModelId,
  onSelectedImageModelIdChange,
  selectedImageVariant,
  imageRuntimeStatus,
  imageQualityPreset,
  activeImageDownloads,
  residentChatModelGb,
  residentChatModelCount,
  imageWidth,
  imageHeight,
  onImageWidthChange,
  onImageHeightChange,
  imageCacheStrategy,
  onImageCacheStrategyChange,
}: ModelProps) {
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
          device: variantEngine === "mflux" ? "mlx" : selectedImageVariant?.engineDevice ?? imageRuntimeStatus.device,
          expectedDevice: variantEngine === "mflux" ? "mlx" : imageRuntimeStatus.expectedDevice,
        }
      : imageRuntimeStatus;
  const hasInstalledImageModels = installedCatalog.length > 0;

  // If the currently-selected model is no longer in the installed list
  // (e.g. the user just deleted it, or the default picked an uninstalled
  // variant), fall back to an installed one (the recommended one first) so
  // the dropdown stays in sync with what's on disk.
  useEffect(() => {
    if (!hasInstalledImageModels) return;
    const stillInstalled = installedCatalog.some((family) =>
      family.variants.some((variant) => variant.id === selectedImageModelId),
    );
    if (!stillInstalled) {
      const opening = defaultImageVariantFor(installedCatalog, null);
      if (opening) onSelectedImageModelIdChange(opening.id);
    }
  }, [installedCatalog, hasInstalledImageModels, selectedImageModelId, onSelectedImageModelIdChange]);

  // What the Studio opens with for this model: its own guidance, and its own steps at the chosen quality (FU-472, M4).
  const stepPresets = imageStepPresets(selectedImageVariant);
  const defaultSteps = stepPresets[imageQualityPreset] ?? stepPresets.balanced;
  const defaultGuidance = selectedImageVariant?.cfgOverride
    ?? (IMAGE_QUALITY_PRESETS.find((preset) => preset.id === imageQualityPreset) ?? IMAGE_QUALITY_PRESETS[1]).guidance;
  const fixedSteps = Boolean(selectedImageVariant?.fixedSteps);
  // CUDA-only controls need an NVIDIA GPU: hidden on a Mac and on a PC without one.
  const showCudaControls = hostSystem ? hasNvidiaGpu(hostSystem) : !isAppleSiliconHost;
  const repoDownload = selectedImageVariant ? activeImageDownloads[imageDownloadRepo(selectedImageVariant)] : undefined;
  // A download of another model's file in the same repo is not this one's (FLUX 3 Klein, 8-bit and 4-bit).
  const selectedImageDownload = selectedImageVariant && isOtherFile(repoDownload, imageDownloadFile(selectedImageVariant)) ? undefined : repoDownload;
  // Nothing installed, and a model asked for on the Models page is on its way: the Studio stands on that one.
  useEffect(() => {
    if (hasInstalledImageModels || selectedImageDownload) return;
    const coming = imageCatalog
      .map((family) => ({
        ...family,
        variants: family.variants.filter((variant) => {
          const download = activeImageDownloads[imageDownloadRepo(variant)];
          return download?.state === "downloading" && !isOtherFile(download, imageDownloadFile(variant));
        }),
      }))
      .filter((family) => family.variants.length > 0);
    const opening = coming.length > 0 ? defaultImageVariantFor(coming, null) : null;
    if (opening) onSelectedImageModelIdChange(opening.id);
  }, [hasInstalledImageModels, selectedImageDownload, imageCatalog, activeImageDownloads, onSelectedImageModelIdChange]);
  const selectedImageDownloadComplete = selectedImageDownload?.state === "completed";

  // Safety estimate for the chosen model × resolution against the active
  // device's memory budget. Surfaces BEFORE the user clicks Generate so
  // FLUX-dev-on-32GB-MPS and similar detonations are caught pre-flight
  // instead of killing the sidecar mid-generate. Same pattern as the
  // video-safety heuristic — see assessImageGenerationSafety docs for the
  // calibration points.
  const safetyInput = useMemo(
    () => ({
      device: selectedImageVariant?.engineDevice ?? imageRuntimeStatus.device ?? imageRuntimeStatus.expectedDevice,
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
      fit: selectedImageVariant?.fit,
      recommendedResolution: selectedImageVariant?.recommendedResolution,
      otherResidentGb: residentChatModelGb,
      otherResidentCount: residentChatModelCount,
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      residentChatModelGb,
      residentChatModelCount,
      imageRuntimeStatus.device,
      imageRuntimeStatus.expectedDevice,
      imageRuntimeStatus.deviceMemoryGb,
      selectedImageVariant?.repo,
      selectedImageVariant?.ggufFile,
      selectedImageVariant?.engine,
      selectedImageVariant?.engineDevice,
      selectedImageVariant?.fit,
      selectedImageVariant?.recommendedResolution,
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
    if (!selectedImageRepo) return; // the models are not listed yet
    const allowedIds = new Set(availableImageCacheStrategies.map((s) => s.id));
    if (!allowedIds.has(imageCacheStrategy)) {
      onImageCacheStrategyChange("none");
    }
  }, [selectedImageRepo, availableImageCacheStrategies, imageCacheStrategy, onImageCacheStrategyChange]);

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
  useEffect(() => {
    const fitted = fitStudioSize(imageWidth, imageHeight, { maxSide: imageMaxSide });
    if (fitted.width !== imageWidth) onImageWidthChange(fitted.width);
    if (fitted.height !== imageHeight) onImageHeightChange(fitted.height);
  }, [imageMaxSide, imageWidth, imageHeight, onImageWidthChange, onImageHeightChange]);

  return {
    installedCatalog,
    hasInstalledImageModels,
    variantEngine,
    bannerRuntimeStatus,
    stepPresets,
    fixedSteps,
    defaultSteps,
    defaultGuidance,
    selectedImageDownload,
    selectedImageDownloadComplete,
    safetyInput,
    imageSafety,
    availableImageCacheStrategies,
    externalImageEngine,
    showSampler,
    showDiffusionCache,
    acceptsGuidance,
    showCfgDecay,
    showPreviewVae,
    showFp8,
    imageMaxSide,
    imageMinSide,
    imageSizeLimit,
  };
}

export type ImageStudioModel = ReturnType<typeof useImageStudioModel>;
