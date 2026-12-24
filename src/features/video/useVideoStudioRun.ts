/**
 * The Video Studio's verdict on the run about to start: why Generate is off (if it is), the memory
 * estimate and its risk, the facts behind the cost strip, and the same risk question asked of any
 * other size or length so the page offers only what this computer can run (D0174).
 */
import { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { cautionCoveredByFit, readVariantFit } from "../../components/models/fit";
import { recommendationRows } from "../../components/recommendedSettings";
import { engineMissingText } from "../../components/studio/engineText";
import { NO_ACK, ackKey, dangerBlocked, isAcked, type DangerAck } from "../../components/studioGating";
import { runEstimateBasis } from "../../components/studioSummary";
import { useBusyAdvice } from "../../hooks/useBusyAdvice";
import { useSdcppCheck } from "../../hooks/useSdcppInstall";
import { defaultNumFramesFor } from "../../hooks/videoStateDefaults";
import { assessVideoGenerationSafety } from "../../utils";
import { LIP_SYNC_MAX_SECONDS, LIP_SYNC_MIN_SECONDS, lipSyncClip, startsPastEnd } from "./lipSyncLogic";
import { useVocalLength } from "./useClipInputs";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { capacityLine as buildCapacityLine } from "./videoCapacity";
import type { SizeRisk } from "./videoStudioFit";
import type { VideoStudioTabProps } from "./videoStudioProps";

export type VideoStudioRun = ReturnType<typeof useVideoStudioRun>;

export function useVideoStudioRun(props: VideoStudioTabProps, model: VideoStudioModel) {
  const {
    residentChatModelGb,
    residentChatModelCount,
    selectedVideoVariant,
    videoBusy,
    videoBusyLabel,
    backendOnline,
    videoStartImage,
    videoLipSync,
    videoWidth,
    onVideoWidthChange,
    videoHeight,
    onVideoHeightChange,
    videoNumFrames,
    onVideoNumFramesChange,
    videoFps,
    videoUseNf4,
  } = props;
  const {
    fixedSampler,
    gpuBundleRestartRequired,
    hasPrompt,
    isDownloaded,
    recommendationAppliers,
    recommendationCurrent,
    selectedVideoRuntimeStatus,
  } = model;
  const { t } = useTranslation("studio");
  const engineCheck = useSdcppCheck(selectedVideoVariant?.engineMissing, selectedVideoVariant?.id);
  // Opt-in acknowledgement that unlocks Generate when the safety heuristic
  // says "danger". We keep this behind an explicit checkbox because on
  // Apple Silicon an MPS kernel-panic can hard-reset the whole machine
  // (not just kill the sidecar) — one confirmed crash report from a 64 GB
  // M4 Max running Wan 2.2 A14B. The checkbox resets whenever the chosen
  // model, resolution, or frame count change so it's a per-configuration
  // override, not a permanent bypass.
  const [dangerAck, setDangerAck] = useState<DangerAck>(NO_ACK);
  const dangerKey = ackKey([selectedVideoVariant?.id, videoWidth, videoHeight, videoNumFrames]);
  const dangerOverrideAck = isAcked(dangerAck, dangerKey);
  const generateButtonLabel = t("videoStudio.generateButton", { defaultValue: "Generate video" });
  // We compute the disable *reason* (not just the boolean) so the user can see
  // inline why a previous failure might have left the button in a stuck state —
  // the hover-only tooltip wasn't enough ("generate stays disabled after a Wan
  // crash" bug report, April 2026). ``null`` means enabled.
  // We defer the danger-safety check until AFTER ``generationSafety`` is
  // computed below — this variable is reassigned a few lines further down
  // to add "danger risk without explicit acknowledgement" to the chain.
  // Keeping the base chain readable here; see ``generateDisabledReason``
  // reassignment after ``generationSafety``.
  const vocal = useVocalLength(selectedVideoVariant?.lipSync ? videoLipSync?.audioPath : null);
  let generateDisabledReason: string | null = !model.hasAnyInstalled
    ? props.catalogLoading
      ? t("videoStudio.noModelsCallout.loading", { defaultValue: "Loading the video models…" })
      : props.videoCatalog.length === 0
        ? t("picturePages.unread.video", { defaultValue: "The list of video models could not be read." })
        : t("videoStudio.disabled.noneInstalled", { defaultValue: "No video model installed." })
    : !selectedVideoVariant
    ? t("videoStudio.disabled.noModel", { defaultValue: "Choose a video model first." })
    : !isDownloaded
      ? t("videoStudio.disabled.notInstalled", {
          defaultValue: "{name} is not installed locally yet.",
          name: selectedVideoVariant.name,
        })
      : selectedVideoVariant.engineMissing
        ? engineMissingText(selectedVideoVariant.engineMissing, engineCheck)
      : gpuBundleRestartRequired
        ? t("videoStudio.disabled.restartRequired", {
            defaultValue: "Restart the backend to activate the newly installed GPU runtime before generating.",
          })
      : !selectedVideoRuntimeStatus.realGenerationAvailable
        ? (selectedVideoRuntimeStatus.message || t("videoStudio.disabled.runtimeNotReady", { defaultValue: "Video runtime is not ready." }))
        : !hasPrompt
          ? t("videoStudio.disabled.noPrompt", { defaultValue: "Write a prompt before generating." })
          : !backendOnline
            ? t("videoStudio.disabled.backendOffline", { defaultValue: "Backend is offline." })
            : videoBusy
              ? (videoBusyLabel ?? t("videoStudio.disabled.busy", { defaultValue: "Busy…" }))
              : null;

  // Safety estimate for the chosen width × height × frames against the active
  // device. We surface this *before* the user hits Generate because on Apple
  // Silicon the failure mode is a hard sidecar crash (MPS assertion → Tauri
  // restart loop), not a graceful error — by the time the user sees "Load
  // failed" in the runtime status, the process has already died. See
  // ``assessVideoGenerationSafety`` for the heuristic and the bug it traces.
  //
  // The figure is the backend's ``fit``, as on Video Models (M25); the size and footprint fields below only serve
  // a model without one.
  const safetyAt = useCallback(
    (width: number, height: number, numFrames: number) =>
      assessVideoGenerationSafety({
        width,
        height,
        numFrames,
        // Before a model loads ``device`` is null: the backend's expected device beats a guess from the browser.
        device: selectedVideoRuntimeStatus.device ?? selectedVideoRuntimeStatus.expectedDevice,
        deviceMemoryGb: selectedVideoRuntimeStatus.deviceMemoryGb,
        baseModelFootprintGb: selectedVideoVariant?.sizeGb,
        runtimeFootprintGb: selectedVideoVariant?.runtimeFootprintGb,
        runtimeFootprintMpsGb: selectedVideoVariant?.runtimeFootprintMpsGb,
        runtimeFootprintCudaGb: selectedVideoVariant?.runtimeFootprintCudaGb,
        runtimeFootprintCpuGb: selectedVideoVariant?.runtimeFootprintCpuGb,
        repo: selectedVideoVariant?.repo,
        useNf4: videoUseNf4 && !selectedVideoVariant?.ggufFile,
        otherResidentGb: residentChatModelGb,
        otherResidentCount: residentChatModelCount,
        fit: selectedVideoVariant?.fit,
        recommendedResolution: selectedVideoVariant?.recommendedResolution,
        recommendedFrames: selectedVideoVariant ? defaultNumFramesFor(selectedVideoVariant.defaultDurationSeconds, undefined, selectedVideoVariant) : null,
        skipAttentionEstimate: fixedSampler,
      }),
    [
      fixedSampler,
      residentChatModelGb,
      residentChatModelCount,
      selectedVideoRuntimeStatus.device,
      selectedVideoRuntimeStatus.expectedDevice,
      selectedVideoRuntimeStatus.deviceMemoryGb,
      selectedVideoVariant?.sizeGb,
      selectedVideoVariant?.runtimeFootprintGb,
      selectedVideoVariant?.runtimeFootprintMpsGb,
      selectedVideoVariant?.runtimeFootprintCudaGb,
      selectedVideoVariant?.runtimeFootprintCpuGb,
      selectedVideoVariant?.repo,
      selectedVideoVariant?.ggufFile,
      selectedVideoVariant?.fit,
      selectedVideoVariant?.recommendedResolution,
      selectedVideoVariant?.defaultDurationSeconds,
      selectedVideoVariant?.frameStep,
      selectedVideoVariant?.frameOffset,
      videoUseNf4,
    ],
  );
  const generationSafety = useMemo(
    () => safetyAt(videoWidth, videoHeight, videoNumFrames),
    [safetyAt, videoWidth, videoHeight, videoNumFrames],
  );
  /** The same verdict for another size or length, so tiles that cannot run are not offered (D0174). */
  const riskAt = useCallback(
    (size: { width: number; height: number }, numFrames: number): SizeRisk => safetyAt(size.width, size.height, numFrames).riskLevel,
    [safetyAt],
  );

  // Danger-level runs are gated behind an explicit acknowledgement because
  // the failure mode on Apple Silicon is a hard MPS kernel panic that can
  // reset the whole machine, not just the sidecar. The base-reason chain
  // above covers "can't generate at all" conditions; this layer covers
  // "could generate but we think it will crash your computer". If the user
  // has ticked the override, we allow the generate — same UX pattern as
  // destructive-operation confirmations elsewhere in the app.
  // A vocal for lip sync needs a start image and a 3 to 8 s clip; the backend refused both with a request-field
  // sentence ("give startImagePath with the audio") after Generate.
  if (generateDisabledReason === null && selectedVideoVariant?.lipSync && videoLipSync?.audioPath) {
    if (!videoStartImage) {
      generateDisabledReason = t("videoStudio.lipSync.needsStill", { defaultValue: "Lip sync starts from a start image: add one above." });
    } else if (!lipSyncClip(videoNumFrames, videoFps).ok) {
      generateDisabledReason = t("videoStudio.disabled.lipSyncLength", {
        defaultValue: "Lip sync needs a clip of {min} to {max} s. Change the clip length.",
        min: LIP_SYNC_MIN_SECONDS,
        max: LIP_SYNC_MAX_SECONDS,
      });
    } else if (startsPastEnd(videoLipSync.start, vocal.facts)) {
      generateDisabledReason = t("clipsPage.startPastEnd", {
        seconds: vocal.facts?.toFixed(1),
        defaultValue: "The vocal is only {seconds} s long, so the clip cannot start there. Choose an earlier start.",
      });
    }
  }
  // The memory comes first: neither a download nor an engine helps a model that takes more than all of it.
  if (selectedVideoVariant && model.hasAnyInstalled && !videoBusy && generationSafety.cannotRun && generationSafety.reason) generateDisabledReason = generationSafety.reason;
  if (generateDisabledReason === null && dangerBlocked(generationSafety.riskLevel, dangerOverrideAck)) {
    generateDisabledReason = generationSafety.onlyJust
      ? t("picturePages.onlyJustBlocked", { defaultValue: "Only just enough memory: tick \"Run anyway\" to go ahead." })
      : t("videoStudio.disabled.dangerLevel", {
          defaultValue:
            "This configuration is likely to crash the backend. Tick \"Run anyway\" in the run estimate after reviewing the warning, or lower resolution/frames/model.",
        });
  }
  // One verdict per row (FU-472): a caution the Models page's fit verdict already covers is not repeated here.
  const videoRiskShown =
    generationSafety.riskLevel === "caution"
    && cautionCoveredByFit(
      readVariantFit(selectedVideoVariant),
      { width: videoWidth, height: videoHeight, frames: videoNumFrames },
      {
        recommendedResolution: selectedVideoVariant?.recommendedResolution,
        defaultFrames: selectedVideoVariant ? defaultNumFramesFor(selectedVideoVariant.defaultDurationSeconds, undefined, selectedVideoVariant) : null,
      },
    )
      ? "safe"
      : generationSafety.riskLevel;
  const generateTitle = generateDisabledReason ?? t("videoStudio.generateTitle", { defaultValue: "Start generating this clip." });
  const generationDisabled = generateDisabledReason !== null;

  // Whether the backend reported the device memory; when it did not, the strip's total is a
  // default and a one-line note under the strip says so.
  const backendReportedMemory =
    selectedVideoRuntimeStatus.deviceMemoryGb != null
    && Number.isFinite(selectedVideoRuntimeStatus.deviceMemoryGb)
    && selectedVideoRuntimeStatus.deviceMemoryGb > 0;
  // The device and capacity facts the old always-on line carried, now the memory item's tooltip.
  const capacityLine = buildCapacityLine(t as unknown as (key: string, options: Record<string, unknown>) => string, {
    device: selectedVideoRuntimeStatus.device,
    activeEngine: selectedVideoRuntimeStatus.activeEngine,
    effectiveDevice: generationSafety.effectiveDevice,
    deviceMemoryGb: generationSafety.deviceMemoryGb,
    memoryReported: backendReportedMemory,
    modelFootprintGb: generationSafety.modelFootprintGb,
    estimatedPeakGb: generationSafety.estimatedPeakGb,
  });

  // Run estimate: the basis chip reads the same rows the recommended-settings panel shows.
  const estimateRows = recommendationRows(
    selectedVideoVariant?.availableLocally ? selectedVideoVariant.recommendedSettings : null,
    recommendationAppliers,
    recommendationCurrent,
  );
  const estimateBasis = runEstimateBasis(estimateRows, selectedVideoVariant?.estimatedGenerationSeconds != null);

  function handleApplySafeSettings(): void {
    const suggestion = generationSafety.suggestion;
    if (!suggestion) return;
    onVideoWidthChange(suggestion.width);
    onVideoHeightChange(suggestion.height);
    onVideoNumFramesChange(suggestion.numFrames);
  }

  // Beside a graphics card the peak is the card's; the computer's own memory holds what is loaded through it (VID-23).
  const { effectiveDevice, cardMemoryUnknown } = generationSafety;
  const inSystemMemory = Boolean(selectedVideoVariant?.fit?.systemMemory);
  const onCard = !inSystemMemory && !cardMemoryUnknown && props.hostSystem?.gpuUnifiedMemory !== true && (effectiveDevice === "cuda" || effectiveDevice === "vulkan");
  const loadGb = (selectedVideoVariant?.fit?.inParts ? selectedVideoVariant.loadMemoryInPartsGb : null) ?? selectedVideoVariant?.loadMemoryGb ?? null;
  // Where the card alone rules the run out, a second figure would only confuse.
  const inRamGb = !onCard ? generationSafety.estimatedPeakGb : generationSafety.riskLevel === "danger" ? null : loadGb;
  /** What the strip measures the peak against: the card, or all of the RAM for a model that does not load through it. */
  const memoryTotalGb = inSystemMemory ? props.hostSystem?.totalMemoryGb ?? null : generationSafety.deviceMemoryGb;
  const busyAdvice = useBusyAdvice(selectedVideoVariant ? inRamGb : null);

  return {
    dangerKey,
    dangerOverrideAck,
    setDangerAck,
    generateButtonLabel,
    generateDisabledReason,
    generateTitle,
    generationDisabled,
    generationSafety,
    videoRiskShown,
    backendReportedMemory,
    capacityLine,
    estimateBasis,
    handleApplySafeSettings,
    busyAdvice,
    vocal,
    onCard,
    memoryTotalGb,
    riskAt,
  };
}
