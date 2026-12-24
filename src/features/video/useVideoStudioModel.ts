/**
 * Everything the Video Studio derives from the chosen model and the engine's state: which rows the
 * picker lists, which controls the model has, what is missing and how to install it, the settings
 * the "Recommended for this machine" panel can apply. No markup; the page's sections read the result.
 */
import { useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { IMAGE_CACHE_STRATEGIES, VIDEO_CACHE_STRATEGY_DEFAULT_THRESH } from "../../constants";
import {
  DEFAULT_MAX_SIDE,
  clampStudioSide,
  fitStudioSize,
  type RecommendationAppliers,
  type RecommendationCurrent,
} from "../../components/recommendedSettings";
import type { VideoCacheStrategyId, VideoRuntimeStatus } from "../../types";
import { defaultVideoVariantFor, videoDownloadStatusForVariant } from "../../utils";
import { hasNvidiaGpu, imageOrVideoVariantPlatformGate, isVariantCompatibleWithHost } from "../../utils/platform";
import { VIDEO_ASPECTS, VIDEO_RESOLUTIONS, nearestAspect, sizeForShortEdge } from "../../utils/sizePresets";
import { slowAlternativeName, slowRowInfo } from "../../utils/slowRows";
import { useVideoStudioInstalls } from "./useVideoStudioInstalls";
import { MLX_VIDEO_SUPPORTED_REPOS, isLtx2DistilledRepo } from "./videoStudioConstants";
import type { VideoStudioTabProps } from "./videoStudioProps";

export type VideoStudioModel = ReturnType<typeof useVideoStudioModel>;

export function useVideoStudioModel(props: VideoStudioTabProps) {
  const {
    videoCatalog,
    hostSystem,
    selectedVideoModelId,
    onSelectedVideoModelIdChange,
    selectedVideoVariant,
    selectedVideoFamily,
    videoRuntimeStatus,
    activeVideoDownloads,
    videoPrompt,
    videoWidth,
    onVideoWidthChange,
    videoHeight,
    onVideoHeightChange,
    videoNumFrames,
    onVideoNumFramesChange,
    videoFps,
    onVideoFpsChange,
    videoSteps,
    onVideoStepsChange,
    videoGuidance,
    onVideoGuidanceChange,
    videoCfgDecay,
    onVideoCfgDecayChange,
    videoPreviewVae,
    onVideoPreviewVaeChange,
    videoFp8LayerwiseCasting,
    onVideoFp8LayerwiseCastingChange,
    videoCacheStrategy,
    onVideoCacheStrategyChange,
    videoCacheRelL1Thresh,
    onVideoCacheRelL1ThreshChange,
    videoFastPreview,
    mlxVideoStatus,
    onRefreshMlxVideoStatus,
  } = props;
  const { t } = useTranslation("studio");
  const installs = useVideoStudioInstalls(props);
  // Only offer variants the user can actually generate with. We include
  // models that are currently downloading because the user will want to keep
  // them selected while the download finishes. Everything else lives in
  // Discover / My Models.
  const studioFamilies = useMemo(
    () =>
      videoCatalog
        .map((family) => ({
          ...family,
          variants: family.variants.filter((variant) => {
            // FU-056: hide platform-incompatible variants entirely so
            // macOS users don't see CUDA-only entries and Win/Linux
            // users don't see mlx-video / mflux MLX-only entries.
            if (
              !isVariantCompatibleWithHost(
                imageOrVideoVariantPlatformGate(variant),
                hostSystem,
              )
            ) {
              return false;
            }
            if (variant.availableLocally) return true;
            if (variant.hasLocalData) return true;
            const downloadState = videoDownloadStatusForVariant(activeVideoDownloads, variant);
            return downloadState?.state === "downloading" || downloadState?.state === "completed";
          }),
        }))
        .filter((family) => family.variants.length > 0),
    [videoCatalog, activeVideoDownloads, hostSystem],
  );
  const hasAnyInstalled = studioFamilies.length > 0;
  // D-44: "Slow on this computer" label for the selected row, with a faster row that runs here.
  const selectedSlow = slowRowInfo(selectedVideoVariant, hostSystem);
  const selectedSlowAlternativeName = slowAlternativeName(
    selectedSlow,
    videoCatalog.flatMap((family) => family.variants),
    hostSystem,
  );

  // Ensure a valid model is selected once the catalog loads. "Valid" means
  // the model is present in ``studioFamilies`` — the installed / in-flight
  // subset the dropdown actually renders options for. Merely being in the
  // full ``videoCatalog`` isn't enough: a ``<select>`` whose ``value``
  // doesn't match any ``<option>`` silently shows the first option
  // visually while React state stays stale, which produces the classic
  // "dropdown says Wan 2.2 but every derived field still says LTX"
  // inconsistency after the previously-selected model is deleted. With
  // nothing installed there is no dropdown to match, and any row will do.
  useEffect(() => {
    const listed = studioFamilies.length > 0 ? studioFamilies : videoCatalog;
    if (listed.some((family) => family.variants.some((variant) => variant.id === selectedVideoModelId))) return;
    const opening = defaultVideoVariantFor(listed);
    if (opening?.id) onSelectedVideoModelIdChange(opening.id);
  }, [selectedVideoModelId, videoCatalog, studioFamilies, onSelectedVideoModelIdChange]);

  // The danger-override acknowledgement belongs to one configuration (see ``dangerKey``): a user who
  // ticked "generate anyway" for a 720×480 × 33-frame Wan 2.2 run does not keep it when they bump
  // frames to 161, because the new configuration has its own risk profile.

  // Probe-on-select for mlx-video. Backend probe is
  // cheap (find_spec + platform check, no torch import) so refreshing
  // when the user picks a Wan/LTX variant gives the chip up-to-date
  // install state. Off-platform the probe returns ``device=null``
  // so the chip stays hidden — see render gate below.
  const isMlxVideoVariant =
    !!selectedVideoVariant?.repo && MLX_VIDEO_SUPPORTED_REPOS.has(selectedVideoVariant.repo);
  const isLtx2DistilledVariant = isLtx2DistilledRepo(selectedVideoVariant?.repo);
  // ltx-2-mlx runs a fixed distilled sampler: steps, guidance, the negative prompt, CFG decay,
  // the preview VAE and the diffusion cache do not exist for it, so they are not offered.
  const fixedSampler = Boolean(
    selectedVideoVariant?.fixedSampler || selectedVideoVariant?.runtime?.toLowerCase().includes("ltx-2-mlx"),
  );
  // The engine sets steps and guidance itself (the distilled LTX rows on every engine), so neither is offered.
  const fixedSteps = fixedSampler || Boolean(selectedVideoVariant?.fixedSteps);
  const ltx2DevSibling = selectedVideoFamily?.variants.find(
    (variant) => variant.repo === selectedVideoVariant?.repo.replace(/-distilled$/i, "-dev"),
  ) ?? null;

  // FU-015 / FU-007: TeaCache patches only ship for FLUX, HunyuanVideo,
  // LTX-Video, CogVideoX, Mochi. Wan2.1 / Wan2.2 are deliberately
  // covered by FBCache instead (the diffusers 0.36 model-agnostic
  // hook) — the upstream ali-vilab teacache_generate.py targets the
  // standalone Wan-Video repo signature, not the diffusers
  // WanTransformer3DModel block layout, so a faithful TeaCache port
  // would need calibration table access we don't have. Hide the
  // TeaCache option for Wan repos so users don't pick it expecting a
  // win that won't materialise (the backend would just runtimeNote
  // "TeaCache not applied" and run the stock pipeline).
  //
  // The mlx-video subprocess path (LTX-2 / LTX-2.3) doesn't go
  // through diffusers cache hooks at all — it shells out to a
  // separate process. Hide both cache strategies there to avoid the
  // false promise.
  const selectedRepo = selectedVideoVariant?.repo ?? "";
  const isWanRepo = selectedRepo.startsWith("Wan-AI/");
  const isMlxVideoSubprocessPath =
    !!selectedRepo && MLX_VIDEO_SUPPORTED_REPOS.has(selectedRepo);
  const availableCacheStrategies = useMemo(() => {
    if (isMlxVideoSubprocessPath) {
      // Subprocess path doesn't see the diffusers transformer.
      return IMAGE_CACHE_STRATEGIES.filter((s) => s.id === "none");
    }
    if (isWanRepo) {
      // FBCache covers Wan; TeaCache patches don't.
      return IMAGE_CACHE_STRATEGIES.filter((s) => s.id !== "teacache");
    }
    return IMAGE_CACHE_STRATEGIES;
  }, [isMlxVideoSubprocessPath, isWanRepo]);

  // If the user previously picked TeaCache then switched to a Wan
  // variant (or to LTX-2 mlx-video), reset the strategy to "none"
  // so the dropdown reflects what's actually available. Avoids
  // submitting a stale id that the backend would have to swallow.
  useEffect(() => {
    const allowedIds = new Set(availableCacheStrategies.map((s) => s.id));
    if (!allowedIds.has(videoCacheStrategy)) {
      onVideoCacheStrategyChange("none");
    }
  }, [availableCacheStrategies, videoCacheStrategy, onVideoCacheStrategyChange]);
  // Fast-preview swap target: only the variants that opt-in via the
  // catalog's ``fastPreviewSiblingId`` field surface the toggle. Today
  // that's LTX-2 dev → distilled; any future model family can opt in
  // by setting the field. We look the sibling up so the toggle copy
  // can name the actual model that would render.
  const fastPreviewSibling =
    selectedVideoVariant?.fastPreviewSiblingId && selectedVideoFamily
      ? selectedVideoFamily.variants.find(
          (variant) => variant.id === selectedVideoVariant.fastPreviewSiblingId,
        ) ?? null
      : null;
  const fastPreviewActive = videoFastPreview && !!fastPreviewSibling;
  useEffect(() => {
    if (isMlxVideoVariant) onRefreshMlxVideoStatus();
  }, [isMlxVideoVariant, onRefreshMlxVideoStatus]);

  // Apple Silicon detection from the probe result rather than a
  // separate user-agent sniff — backend reports device="mps" or
  // expectedDevice="mps" only on Darwin arm64.
  const isAppleSiliconHost =
    mlxVideoStatus !== null
    && (mlxVideoStatus.device === "mps" || mlxVideoStatus.expectedDevice === "mps");
  // CUDA-only controls (NF4, FP8) need an NVIDIA GPU: hidden on a Mac and on a PC without one.
  const showCudaControls = hostSystem ? hasNvidiaGpu(hostSystem) : !isAppleSiliconHost;
  // The 4-bit switch quantizes full-size weights as they load: a row that ships 4-bit or as a GGUF quant has no use for it.
  const rowAlready4Bit = Boolean(selectedVideoVariant?.ggufFile)
    || /nf4|4-?bit/i.test(`${selectedVideoVariant?.repo ?? ""} ${selectedVideoVariant?.name ?? ""}`);
  const showNf4 = showCudaControls && !rowAlready4Bit;
  // Per-model size limit (``maxSide`` from the catalog; 4096 when the backend sends none).
  const activeVideoAspect = nearestAspect(videoWidth, videoHeight, VIDEO_ASPECTS);
  // A tile is marked only when its size is the one that is set (VID-17): 768 x 512 is not SD's 896 x 512.
  const activeVideoResolution = VIDEO_RESOLUTIONS.find((item) => {
    const size = sizeForShortEdge(activeVideoAspect ?? VIDEO_ASPECTS[0], item.shortEdge);
    return size.width === videoWidth && size.height === videoHeight;
  }) ?? null;
  const videoMaxSide = selectedVideoVariant?.maxSide && selectedVideoVariant.maxSide > 0
    ? selectedVideoVariant.maxSide
    : DEFAULT_MAX_SIDE;
  const videoSizeLimit = { maxSide: videoMaxSide, maxPixels: selectedVideoVariant?.maxPixels ?? null };
  const videoSizeStep = selectedVideoVariant?.sizeStep ?? 16;
  // Once for each model: a side that is being typed is limited when its field is left, and leaves the other one alone.
  useEffect(() => {
    const fitted = fitStudioSize(videoWidth, videoHeight, { maxSide: videoMaxSide });
    if (fitted.width !== videoWidth) onVideoWidthChange(fitted.width);
    if (fitted.height !== videoHeight) onVideoHeightChange(fitted.height);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [videoMaxSide]);

  // "Recommended for this machine": applied through the same setters as the controls
  // below, and only for settings this variant shows (ltx-2-mlx: size, frames and fps).
  const showVideoDiffusionCache = !fixedSampler && !isMlxVideoSubprocessPath;
  const recommendationAppliers = useMemo<RecommendationAppliers>(() => {
    const allowedCache = new Set(availableCacheStrategies.map((strategy) => strategy.id as string));
    return {
      width: (value) => onVideoWidthChange(clampStudioSide(value, { maxSide: videoMaxSide }, 832)),
      height: (value) => onVideoHeightChange(clampStudioSide(value, { maxSide: videoMaxSide }, 480)),
      numFrames: onVideoNumFramesChange,
      fps: onVideoFpsChange,
      steps: fixedSteps ? undefined : onVideoStepsChange,
      guidance: fixedSteps ? undefined : onVideoGuidanceChange,
      cfgDecay: fixedSampler ? undefined : onVideoCfgDecayChange,
      previewVae: fixedSampler ? undefined : onVideoPreviewVaeChange,
      cacheStrategy: showVideoDiffusionCache
        ? (value) => {
            if (allowedCache.has(value)) onVideoCacheStrategyChange(value as VideoCacheStrategyId);
          }
        : undefined,
      cacheThreshold: showVideoDiffusionCache ? onVideoCacheRelL1ThreshChange : undefined,
      fp8LayerwiseCasting: showCudaControls && !fixedSampler ? onVideoFp8LayerwiseCastingChange : undefined,
    };
  }, [
    availableCacheStrategies, videoMaxSide, fixedSampler, fixedSteps, showVideoDiffusionCache, showCudaControls,
    onVideoWidthChange, onVideoHeightChange, onVideoNumFramesChange, onVideoFpsChange,
    onVideoStepsChange, onVideoGuidanceChange, onVideoCfgDecayChange, onVideoPreviewVaeChange,
    onVideoCacheStrategyChange, onVideoCacheRelL1ThreshChange, onVideoFp8LayerwiseCastingChange,
  ]);
  const recommendationCurrent = useMemo<RecommendationCurrent>(() => ({
    width: videoWidth,
    height: videoHeight,
    numFrames: videoNumFrames,
    fps: videoFps,
    steps: videoSteps,
    guidance: videoGuidance,
    cfgDecay: videoCfgDecay,
    previewVae: videoPreviewVae,
    cacheStrategy: videoCacheStrategy,
    cacheThreshold: videoCacheRelL1Thresh ?? VIDEO_CACHE_STRATEGY_DEFAULT_THRESH[videoCacheStrategy],
    fp8LayerwiseCasting: videoFp8LayerwiseCasting,
  }), [
    videoWidth, videoHeight, videoNumFrames, videoFps, videoSteps, videoGuidance, videoCfgDecay,
    videoPreviewVae, videoCacheStrategy, videoCacheRelL1Thresh, videoFp8LayerwiseCasting,
  ]);

  const mlxVideoMissing =
    !fixedSampler
    && isAppleSiliconHost
    && !mlxVideoStatus.realGenerationAvailable
    && (mlxVideoStatus.missingDependencies ?? []).includes("mlx-video");
  const mlxVideoInstalledScaffold =
    !fixedSampler
    && isAppleSiliconHost
    && !mlxVideoStatus.realGenerationAvailable
    && !(mlxVideoStatus.missingDependencies ?? []).includes("mlx-video");

  const downloadState = useMemo(
    () => (selectedVideoVariant ? videoDownloadStatusForVariant(activeVideoDownloads, selectedVideoVariant) : undefined),
    [activeVideoDownloads, selectedVideoVariant],
  );
  const isDownloading = downloadState?.state === "downloading";
  const isDownloaded =
    !!selectedVideoVariant && (selectedVideoVariant.availableLocally || downloadState?.state === "completed");
  const hasPrompt = videoPrompt.trim().length > 0;
  // Only the ltx-2-mlx engine: a distilled LTX-2 on diffusers (NVIDIA) also has a fixed sampler.
  const ltx2MlxEngine = Boolean(selectedVideoVariant?.runtime?.toLowerCase().includes("ltx-2-mlx"));
  const selectedVideoRuntimeStatus: VideoRuntimeStatus = ltx2MlxEngine
    ? {
        ...videoRuntimeStatus,
        activeEngine: "ltx-2-mlx",
        device: "mlx",
        expectedDevice: "mlx",
        realGenerationAvailable: true,
        message: t("videoStudio.ltx2.engineMessage", {
          defaultValue: "This model runs on its own MLX engine (ltx-2-mlx) on the Apple GPU, with sound.",
        }),
      }
    : isMlxVideoVariant && mlxVideoStatus?.realGenerationAvailable
      ? {
          ...mlxVideoStatus,
          deviceMemoryGb: mlxVideoStatus.deviceMemoryGb ?? videoRuntimeStatus.deviceMemoryGb,
        }
      : selectedVideoVariant?.engine === "sdcpp"
        ? {
            // Its own program: the state of PyTorch says nothing about it, and ``engineMissing`` says when it is not here.
            ...videoRuntimeStatus,
            activeEngine: "stable-diffusion.cpp",
            device: selectedVideoVariant.engineDevice ?? videoRuntimeStatus.device,
            realGenerationAvailable: true,
            torchInstallWarning: null,
            message: t("videoStudio.sdcpp.engineMessage", { defaultValue: "This model runs on stable-diffusion.cpp." }),
          }
        : videoRuntimeStatus;

  return {
    ...installs,
    studioFamilies,
    hasAnyInstalled,
    selectedSlow,
    selectedSlowAlternativeName,
    isMlxVideoVariant,
    isLtx2DistilledVariant,
    fixedSampler,
    fixedSteps,
    ltx2DevSibling,
    isWanRepo,
    isMlxVideoSubprocessPath,
    availableCacheStrategies,
    fastPreviewSibling,
    fastPreviewActive,
    isAppleSiliconHost,
    showCudaControls,
    showNf4,
    activeVideoAspect,
    activeVideoResolution,
    videoSizeStep,
    videoMaxSide,
    videoSizeLimit,
    recommendationAppliers,
    recommendationCurrent,
    mlxVideoMissing,
    mlxVideoInstalledScaffold,
    downloadState,
    isDownloading,
    isDownloaded,
    hasPrompt,
    ltx2MlxEngine,
    selectedVideoRuntimeStatus,
  };
}
