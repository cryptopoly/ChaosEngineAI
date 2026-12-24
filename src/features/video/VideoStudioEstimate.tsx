/**
 * The Video Studio's cost strip, pinned under the form (D0173): time and peak memory beside
 * Generate, the danger-level "Run anyway" box, and under it the one reason Generate is off.
 */
import { useTranslation } from "react-i18next";
import { RunEstimateStrip } from "../../components/RunEstimateStrip";
import { SlowRowNote } from "../../components/SlowRowNote";
import { formatGb } from "../../utils/format";
import { variantSeconds } from "../../utils/timeEstimate";
import { videoRunSteps } from "../../utils/videos";
import { useClipProgress } from "./clipProgress";
import type { VideoStudioModel } from "./useVideoStudioModel";
import type { VideoStudioRun } from "./useVideoStudioRun";
import type { VideoStudioTabProps } from "./videoStudioProps";

export function VideoStudioEstimate({ p, m, run }: { p: VideoStudioTabProps; m: VideoStudioModel; run: VideoStudioRun }) {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  const progress = useClipProgress();
  const { generationSafety } = run;
  const { cardMemoryUnknown } = generationSafety;
  // Fast preview runs the quick sibling, not the chosen model.
  const runs = m.fastPreviewActive ? m.fastPreviewSibling : variant;

  return (
    <>
      {m.selectedSlow ? <SlowRowNote info={m.selectedSlow} alternativeName={m.selectedSlowAlternativeName} /> : null}
      {/*
        Danger-level runs stay off until the box is ticked; the tick belongs to one model, size
        and frame count (see `dangerKey`). Warning-level runs still generate freely.
      */}
      <RunEstimateStrip
        hideUnknown
        onProcessor={variant?.fit?.onProcessor}
        seconds={variantSeconds(runs, "video", { width: p.videoWidth, height: p.videoHeight, frames: p.videoNumFrames, steps: videoRunSteps(runs, p.videoSteps) })}
        peakGb={variant ? generationSafety.estimatedPeakGb : null}
        totalGb={variant ? run.memoryTotalGb : null}
        diskMb={null}
        basis={run.estimateBasis}
        risk={variant ? run.videoRiskShown : "safe"}
        busy={run.busyAdvice}
        ack={generationSafety.cannotRun ? undefined : { checked: run.dangerOverrideAck, onChange: (checked) => run.setDangerAck({ key: run.dangerKey, checked }) }}
        memoryTitle={variant && !cardMemoryUnknown ? run.capacityLine : undefined}
        cardMemoryUnknown={cardMemoryUnknown}
        onCard={run.onCard}
        action={
          <button
            className="primary-button"
            type="button"
            disabled={run.generationDisabled}
            title={run.generateTitle}
            onClick={() => p.onGenerateVideo({ runAnyway: run.dangerOverrideAck })}
          >
            {run.generateButtonLabel}
          </button>
        }
      />
      {p.videoBusy && (progress || p.videoBusyLabel) ? (
        // The run's own card reads its phases out; the steps would be read out one by one here.
        <p className="busy-indicator" role={progress ? undefined : "status"}>
          <span className="busy-dot" />
          {progress ?? p.videoBusyLabel}
        </p>
      ) : null}
      {variant && !run.backendReportedMemory && !cardMemoryUnknown ? (
        <p className="muted-text">
          {t("videoStudio.memory.defaultFallback", {
            defaultValue: "~{value} (default — restart backend for real detection)",
            value: formatGb(generationSafety.deviceMemoryGb),
          })}
        </p>
      ) : null}
      {/*
        The reason is on the page, not only in the button's tooltip: a button left off after a
        failed run was otherwise hard to diagnose.
      */}
      {run.generateDisabledReason && !p.videoBusy ? (
        <p className="muted-text">{t("videoStudio.disabledHint", { defaultValue: "Generate disabled: {reason}", reason: run.generateDisabledReason })}</p>
      ) : null}
    </>
  );
}
