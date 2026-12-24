import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { useReducedMotion } from "../hooks/useReducedMotion";
import { HiddenRunReady, useHideableRun } from "./HiddenRun";
import { LiveProgress, type LiveProgressPhase } from "./LiveProgress";
import { SoundBadge } from "./SoundBadge";
import type { ClipFailure } from "../features/video/clipFailure";
import { ClipFailureNote } from "../features/video/ClipFailureNote";
import { clipProgressLine, timeLeftText, useSayClipProgress, useStepSecondsLeft } from "../features/video/clipProgress";
import { fetchVideoOutputBlobUrl } from "../api";
import { useOwnRunProgress } from "../hooks/useOwnRunProgress";
import { number, formatImageTimestamp } from "../utils";
import type { TabId, VideoModelVariant, VideoOutputArtifact } from "../types";

export interface VideoGenerationRunInfo {
  modelName: string;
  prompt: string;
  numFrames: number;
  fps: number;
  steps: number;
  needsPipelineLoad: boolean;
  /** The page's own id of the run, which the backend may name in its progress. */
  runId?: string;
  /** The same run again, with the settings it was started with. */
  retry?: () => void;
  /** The same run with the person's yes to it, where only the estimate of its memory stopped it (D0308). */
  runAnyway?: () => void;
}

export interface VideoGenerationModalProps {
  showVideoGenerationModal: boolean;
  videoBusy: boolean;
  videoGenerationStartedAt: number | null;
  videoGenerationError: ClipFailure | null;
  videoGenerationCancelled: boolean;
  videoGenerationCancelling: boolean;
  /** After a cancel: a model is still loaded (the runtime reports one; sd.cpp runs keep none). */
  modelStillLoaded?: boolean;
  videoGenerationArtifact: VideoOutputArtifact | null;
  videoGenerationRunInfo: VideoGenerationRunInfo | null;
  selectedVideoVariant: VideoModelVariant | null;
  onShowVideoGenerationModalChange: (show: boolean) => void;
  onActiveTabChange: (tab: TabId) => void;
  onRevealPath: (path: string) => void;
  onDeleteArtifact: (artifactId: string) => void;
  onCancelGeneration: () => void;
}

/**
 * Mirrors ImageGenerationModal: shows a LiveProgress bar driven by the
 * backend ProgressTracker while the diffusers pipeline runs, then swaps to
 * the rendered clip the moment the response lands.
 *
 * Video generation is the longest single operation in the app — easily
 * 60-300s on consumer hardware — so the progress bar matters more here than
 * in any other surface. The phases mirror the backend's ProgressTracker
 * states (loading / encoding / diffusing / decoding / saving) so the
 * realProgress signal can drive the bar in real time.
 */
export function VideoGenerationModal({
  showVideoGenerationModal,
  videoBusy: pageBusy,
  videoGenerationStartedAt,
  videoGenerationError,
  videoGenerationCancelled,
  videoGenerationCancelling,
  modelStillLoaded = false,
  videoGenerationArtifact,
  videoGenerationRunInfo,
  selectedVideoVariant,
  onShowVideoGenerationModalChange,
  onActiveTabChange,
  onRevealPath,
  onDeleteArtifact,
  onCancelGeneration,
}: VideoGenerationModalProps) {
  const { t } = useTranslation("studio");
  // With the dialog hidden an install or an unload may run too: that is not this run.
  const videoBusy = pageBusy && videoGenerationStartedAt !== null;
  // Hook ordering rule: invoke even when hidden so React's render order
  // stays consistent across mounts/unmounts.
  const realProgress = useOwnRunProgress("video", videoBusy ? videoGenerationStartedAt : null, videoGenerationRunInfo?.runId ?? null);
  const tf = t as unknown as Parameters<typeof timeLeftText>[0];
  const timeLeft = timeLeftText(tf, useStepSecondsLeft(realProgress), realProgress?.message);
  useSayClipProgress(clipProgressLine(tf, realProgress, videoGenerationRunInfo?.numFrames ?? 0, timeLeft));
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoLoadError, setVideoLoadError] = useState<string | null>(null);
  const activeUrlRef = useRef<string | null>(null);
  const reducedMotion = useReducedMotion();

  // Fetch the mp4 blob whenever a fresh artifact lands. We can't point
  // <video src> directly at the auth-protected /file endpoint — the tag
  // doesn't send custom headers — so we mirror VideoGalleryTab's blob trick.
  useEffect(() => {
    if (!videoGenerationArtifact) {
      setVideoUrl(null);
      setVideoLoadError(null);
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
      return;
    }
    let cancelled = false;
    setVideoLoadError(null);
    fetchVideoOutputBlobUrl(videoGenerationArtifact.artifactId)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        if (activeUrlRef.current) URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = url;
        setVideoUrl(url);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setVideoLoadError(err instanceof Error ? err.message : t("video.modal.loadError", { defaultValue: "Could not load video." }));
      });
    return () => {
      cancelled = true;
    };
  }, [videoGenerationArtifact?.artifactId]);

  // Cleanup the blob URL on unmount so the browser can free the mp4 buffer.
  useEffect(() => {
    return () => {
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
    };
  }, []);

  const dialogRef = useRef<HTMLDivElement>(null);
  const close = () => onShowVideoGenerationModalChange(false);
  const { hidden, hide, open, render: renderHidden } = useHideableRun("video", {
    show: showVideoGenerationModal,
    busy: videoBusy,
    startedAt: videoGenerationStartedAt,
    ended: Boolean(videoGenerationError) || videoGenerationCancelled,
    result: videoGenerationArtifact !== null,
    onClose: close,
    dialog: dialogRef,
  });

  // A dialog to assistive tech, with focus kept in it; Escape hides it while the run goes on and closes it after (B0251, M9).
  const titleId = useId();
  useDialogFocus(dialogRef, { active: showVideoGenerationModal && !hidden, onEscape: videoBusy ? hide : close });

  const ready = <HiddenRunReady kind="video">{t("video.modal.ready", { defaultValue: "Video ready" })}</HiddenRunReady>;
  if (!showVideoGenerationModal) {
    return ready;
  }

  const runInfo = videoGenerationRunInfo;
  const steps = runInfo?.steps ?? 50;
  const numFrames = runInfo?.numFrames ?? 0;
  // Estimates are *fallback* — when the backend tracker publishes step counts,
  // LiveProgress drives the bar from the real signal. The estimates still set
  // the proportional widths of each phase block so diffusion doesn't fill the
  // entire bar in one second when an estimate is way off.
  // Video diffusion is heavier per-step than image: ~5-12s/step on Apple
  // Silicon, depending on resolution.
  const diffuseEstimate = Math.max(60, Math.round(steps * 8));
  const decodeEstimate = Math.max(15, Math.round(numFrames * 0.4));
  const videoPhases: LiveProgressPhase[] = [
    ...(runInfo?.needsPipelineLoad
      ? [{ id: "loading", label: t("video.modal.phaseLoading", { defaultValue: "Loading model into memory" }), estimatedSeconds: 60 }]
      : []),
    { id: "encoding", label: t("video.modal.phaseEncoding", { defaultValue: "Encoding prompt" }), estimatedSeconds: 8 },
    {
      id: "diffusing",
      label: numFrames > 0
        ? t("video.modal.phaseDiffusing", {
          count: numFrames,
          defaultValue: "Diffusing {count, plural, one {# frame} other {# frames}}",
        })
        : t("video.modal.phaseDiffusingFrames", { defaultValue: "Diffusing frames" }),
      estimatedSeconds: diffuseEstimate,
    },
    { id: "decoding", label: t("video.modal.phaseEncodingMp4", { defaultValue: "Encoding mp4" }), estimatedSeconds: decodeEstimate },
    { id: "saving", label: t("video.modal.phaseSaving", { defaultValue: "Saving to gallery" }), estimatedSeconds: 4 },
  ];

  const artifact = videoGenerationArtifact;
  const clipSeconds = artifact
    ? artifact.clipDurationSeconds || artifact.numFrames / Math.max(1, artifact.fps)
    : 0;

  const runningTitle = videoGenerationCancelling
    ? t("video.modal.cancelling", { defaultValue: "Cancelling..." })
    : t("video.modal.generating", { defaultValue: "Generating video" });
  const title = videoBusy
    ? runningTitle
    : videoGenerationCancelled
      ? t("video.modal.cancelled", { defaultValue: "Video generation cancelled" })
      : videoGenerationError
        ? t("video.modal.failed", { defaultValue: "Video generation failed" })
        : t("video.modal.ready", { defaultValue: "Video ready" });

  // Everything but a finished clip is the same in the dialog and, while that is hidden, on the page.
  const running = videoBusy ? (
    <LiveProgress
      title={runningTitle}
      subtitle={runInfo?.modelName ?? selectedVideoVariant?.name ?? undefined}
      startedAt={videoGenerationStartedAt}
      accent="image"
      phases={videoPhases}
      realProgress={realProgress}
      stepNote={timeLeft}
    />
  ) : videoGenerationCancelled ? (
    <div className="callout">
      <p>{t("video.modal.cancelledBody", { defaultValue: "You cancelled this generation. No clip was saved." })}</p>
      {modelStillLoaded ? (
        <p className="muted-text">
          {t("video.modal.modelStillLoaded", {
            defaultValue: "The model is still loaded — next Generate will start without the cold-start wait.",
          })}
        </p>
      ) : null}
    </div>
  ) : videoGenerationError ? (
    <ClipFailureNote failure={videoGenerationError} />
  ) : null;
  const buttons = videoBusy ? (
    <>
      <button className="secondary-button" type="button" onClick={hidden ? open : hide}>
        {hidden
          ? t("video.modal.showProgress", { defaultValue: "Show progress" })
          : t("video.modal.hide", { defaultValue: "Hide" })}
      </button>
      <button
        className="secondary-button danger-button"
        type="button"
        onClick={onCancelGeneration}
        disabled={videoGenerationCancelling}
      >
        {videoGenerationCancelling
          ? t("video.modal.cancelling", { defaultValue: "Cancelling..." })
          : t("video.modal.cancelGeneration", { defaultValue: "Cancel generation" })}
      </button>
    </>
  ) : (
    <>
      {videoGenerationError && !videoGenerationCancelled && runInfo?.retry ? (
        <button className="secondary-button" type="button" onClick={runInfo.retry} disabled={pageBusy}>
          {t("video.modal.tryAgain", { defaultValue: "Try again" })}
        </button>
      ) : null}
      {videoGenerationError?.canRunAnyway && !videoGenerationCancelled && runInfo?.runAnyway ? (
        <button className="secondary-button" type="button" onClick={runInfo.runAnyway} disabled={pageBusy}>
          {t("clipsPage.runAnyway", { defaultValue: "Run anyway" })}
        </button>
      ) : null}
      <button className="primary-button" type="button" onClick={close}>
        {videoGenerationError || videoGenerationCancelled
          ? t("video.modal.close", { defaultValue: "Close" })
          : t("video.modal.done", { defaultValue: "Done" })}
      </button>
    </>
  );

  if (hidden) {
    return (
      <>
        {ready}
        {running && renderHidden(
          <>
            {videoBusy ? null : <strong>{title}</strong>}
            {running}
            <div className="button-row">{buttons}</div>
          </>,
        )}
      </>
    );
  }

  return (
    <div className="modal-overlay image-result-modal">
      <div ref={dialogRef} className="modal-content" role="dialog" aria-modal="true" aria-labelledby={titleId} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <h3 id={titleId}>{title}</h3>
          {!videoBusy && !videoGenerationError && !videoGenerationCancelled && artifact ? (
            <p>
              {artifact.modelName} · {formatImageTimestamp(artifact.createdAt)}
            </p>
          ) : null}
        </div>
        <div className="modal-body">
          {running ?? (artifact ? (
            <div className="image-generation-result">
              <div className="image-generation-preview-shell">
                {videoUrl ? (
                  <video
                    className="image-generation-preview"
                    src={videoUrl}
                    controls
                    loop
                    // The user just pressed Generate, so a clip with sound may start with sound;
                    // clips without sound stay muted so autoplay is never refused.
                    muted={!artifact.hasAudio}
                    playsInline
                    autoPlay={!reducedMotion}
                    preload="metadata"
                  />
                ) : (
                  <div
                    className="image-generation-preview"
                    style={{ display: "grid", placeItems: "center", minHeight: 220 }}
                  >
                    <span className="muted-text">{videoLoadError ?? t("video.modal.loadingClip", { defaultValue: "Loading clip..." })}</span>
                  </div>
                )}
              </div>
              <div className="image-generation-info">
                <div className="chip-row">
                  <span className="badge success">{t("video.modal.savedToGallery", { defaultValue: "Saved to Gallery" })}</span>
                  {artifact.runtimeLabel ? <span className="badge subtle">{artifact.runtimeLabel}</span> : null}
                  {artifact.hasAudio ? <SoundBadge /> : null}
                </div>
                <div>
                  <h3>{artifact.modelName}</h3>
                  <p className="image-output-prompt">{artifact.prompt}</p>
                  {artifact.runtimeNote ? <p className="muted-text">{artifact.runtimeNote}</p> : null}
                </div>
                <div className="image-output-meta">
                  <span>{artifact.width} x {artifact.height}</span>
                  <span>{t("video.modal.framesCount", { count: artifact.numFrames, defaultValue: "{count, plural, one {# frame} other {# frames}}" })}</span>
                  <span>{artifact.fps} fps</span>
                  <span>{t("video.modal.clipLength", { seconds: number(clipSeconds), defaultValue: "{seconds}s clip" })}</span>
                  <span>{t("video.modal.stepsCount", { count: artifact.steps, defaultValue: "{count, plural, one {# step} other {# steps}}" })}</span>
                  {/* 1 or less is no guidance: the model ignores it (M19). */}
                  {artifact.guidance > 1 ? <span>CFG {artifact.guidance}</span> : null}
                  <span>{t("video.modal.seedValue", { seed: artifact.seed, defaultValue: "Seed {seed}" })}</span>
                  <span>{t("video.modal.renderTime", { seconds: number(artifact.durationSeconds), defaultValue: "{seconds}s render" })}</span>
                </div>
                <div className="button-row">
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={() => {
                      onShowVideoGenerationModalChange(false);
                      onActiveTabChange("video-gallery");
                    }}
                  >
                    {t("video.modal.openGallery", { defaultValue: "Open Gallery" })}
                  </button>
                  {artifact.videoPath ? (
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => onRevealPath(artifact.videoPath as string)}
                    >
                      {t("video.modal.revealFile", { defaultValue: "Reveal file" })}
                    </button>
                  ) : null}
                  <button
                    className="secondary-button danger-button"
                    type="button"
                    onClick={() => onDeleteArtifact(artifact.artifactId)}
                  >
                    {t("video.modal.delete", { defaultValue: "Delete" })}
                  </button>
                </div>
              </div>
            </div>
          ) : null)}
        </div>
        <div className="modal-footer">{buttons}</div>
      </div>
    </div>
  );
}
