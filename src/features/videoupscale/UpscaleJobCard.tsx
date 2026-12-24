/**
 * One upscale job as the large item of the Upscale result area: its state in words, frames done of total with the
 * time left from the measured speed. Done, it shows where the film went and the first frame of the input beside the
 * first frame of the result, and the film once played. The buttons its state allows (``jobButtons``) are the result
 * area's actions (``UpscaleResult``).
 */
import { useRef, type SyntheticEvent } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import type { VideoUpscaleJob } from "../../api/videoUpscale";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import { etaParts, etaSeconds, fileNameOf, percentDone, type UpscaleMediaView } from "./upscaleLogic";

export interface UpscaleJobViewProps {
  job: VideoUpscaleJob;
  /** The quality row's label ("Fast"), when known. */
  modelLabel: string | null;
  /** The first frames of the input and the output, and the film once played, for the before/after. */
  media: UpscaleMediaView;
}

export function etaText(seconds: number | null, t: TFunction<"studio">): string | null {
  if (seconds == null) return null;
  const parts = etaParts(seconds);
  if (parts.unit === "seconds") return t("videoUpscale.job.etaSeconds", { defaultValue: "about {count} s left", count: parts.value });
  if (parts.unit === "minutes") return t("videoUpscale.job.etaMinutes", { defaultValue: "about {count} min left", count: parts.value });
  return t("videoUpscale.job.etaHours", { defaultValue: "about {hours} h {minutes} min left", hours: parts.value, minutes: parts.minutes ?? 0 });
}

/** The job's state in one line. */
export function stateText(job: VideoUpscaleJob, t: TFunction<"studio">): string {
  switch (job.state) {
    case "queued":
      return t("videoUpscale.job.queued", { defaultValue: "Waiting for another job on the GPU to finish." });
    case "running":
      return t("videoUpscale.job.running", { defaultValue: "Upscaling…" });
    case "done":
      return t("videoUpscale.job.done", { defaultValue: "Done." });
    case "failed":
      return t("videoUpscale.job.failed", { defaultValue: "Stopped with an error: {error}", error: job.error || "?" });
    case "cancelled":
      if (job.keptFrames === 0) return t("videoUpscale.again.cancelledStart", { defaultValue: "Cancelled. Nothing was finished yet, so Resume starts from the beginning." });
      return t("videoUpscale.job.cancelled", { defaultValue: "Cancelled. The finished parts are kept, so Resume carries on from there." });
    case "interrupted":
    default:
      if (job.keptFrames === 0) return t("videoUpscale.again.interruptedStart", { defaultValue: "Stopped when the app closed. Nothing was finished yet, so Resume starts from the beginning." });
      return t("videoUpscale.job.interrupted", { defaultValue: "Stopped when the app closed. Resume carries on from where it stopped." });
  }
}

/** "120 of 2,400 frames" with the time left when there is a measured speed. */
export function progressText(job: VideoUpscaleJob, t: TFunction<"studio">): string {
  const frames = t("videoUpscale.job.frames", {
    defaultValue: "{done, number} of {total, number} frames",
    done: job.framesDone,
    total: job.framesTotal,
  });
  const eta = etaText(etaSeconds(job), t);
  const speed = job.state === "running" && job.framesPerSecond
    ? t("videoUpscale.job.speed", { defaultValue: "{fps} frames a second", fps: job.framesPerSecond })
    : null;
  return [frames, speed, eta].filter(Boolean).join(" · ");
}

export function UpscaleJobView({ job, modelLabel, media }: UpscaleJobViewProps) {
  const { t } = useTranslation("studio");
  const percent = percentDone(job);
  const done = job.state === "done";
  const failed = job.state === "failed";
  // As in the gallery: with less movement asked for, the films wait on their first frame for the Play control. A film
  // the person asked for (Play the result) plays.
  const autoPlay = !useReducedMotion() || Boolean(media.asked);
  // The result's controls drive both players, so the two stay on the same moment.
  const beforeRef = useRef<HTMLVideoElement>(null);
  const follow = (event: SyntheticEvent<HTMLVideoElement>) => {
    const before = beforeRef.current;
    const after = event.currentTarget;
    if (!before) return;
    if (Math.abs(before.currentTime - after.currentTime) > 0.15) before.currentTime = after.currentTime;
    if (after.paused) before.pause();
    else void before.play().catch(() => {});
  };

  return (
    <div className={`callout video-upscale-job${failed ? " error" : ""}`} data-state={job.state}>
      <div className="video-upscale-job__head">
        <strong title={job.input}>{fileNameOf(job.input)}</strong>
        <span className="badge muted">
          {t("videoUpscale.job.target", { defaultValue: "to {width} × {height}", width: job.width, height: job.height })}
        </span>
        {modelLabel ? <span className="badge subtle">{modelLabel}</span> : null}
      </div>
      <p className={failed ? "error-text" : undefined}>{stateText(job, t)}</p>
      {!done ? (
        <div className="video-upscale-job__progress">
          <progress max={100} value={percent} aria-label={t("videoUpscale.job.progressLabel", { defaultValue: "Upscale progress" })} />
          <span className="muted-text">{percent}% · {progressText(job, t)}</span>
        </div>
      ) : null}
      {done ? (
        <>
          <p className="muted-text" title={job.output}>
            {t("videoUpscale.job.savedAs", { defaultValue: "Saved as {path}", path: job.output })}
          </p>
          <div className="video-upscale-compare">
            <figure>
              <figcaption>{t("videoUpscale.compare.before", { defaultValue: "Before" })}</figcaption>
              {media.inputPlayUrl ? (
                <video ref={beforeRef} src={media.inputPlayUrl} poster={media.inputFrameUrl ?? undefined} muted autoPlay={autoPlay} loop playsInline />
              ) : media.inputFrameUrl ? (
                <img src={media.inputFrameUrl} alt={t("videoUpscale.compare.beforeAlt", { defaultValue: "First frame of the original video" })} />
              ) : (
                <div className="video-upscale-compare__empty muted-text">
                  {media.loading
                    ? t("videoUpscale.compare.loading", { defaultValue: "Loading the first frame…" })
                    : t("videoUpscale.compare.beforeMissing", { defaultValue: "No preview of this file in the app." })}
                </div>
              )}
            </figure>
            <figure>
              <figcaption>
                {t("videoUpscale.compare.after", { defaultValue: "After ({width} × {height})", width: job.width, height: job.height })}
              </figcaption>
              {media.playUrl ? (
                <video src={media.playUrl} poster={media.outputFrameUrl ?? undefined} controls muted autoPlay={autoPlay} loop playsInline
                  onPlay={follow} onPause={follow} onSeeked={follow} onTimeUpdate={follow} />
              ) : media.outputFrameUrl ? (
                <img src={media.outputFrameUrl} alt={t("videoUpscale.compare.afterAlt", { defaultValue: "First frame of the upscaled video" })} />
              ) : (
                <div className="video-upscale-compare__empty muted-text">
                  {media.loading
                    ? t("videoUpscale.compare.loading", { defaultValue: "Loading the first frame…" })
                    : t("videoUpscale.compare.afterOpen", { defaultValue: "Open the result to compare it at full size." })}
                </div>
              )}
            </figure>
          </div>
          {media.playState === "missing" ? (
            <p className="muted-text">
              {t("videoUpscale.compare.playMissing", {
                defaultValue: "The app cannot play this video itself: it was moved or deleted, or its folder is no longer the one in use. Try Open the result or Show in folder.",
              })}
            </p>
          ) : null}
          {media.playState === "error" ? (
            <p className="error-text">{t("videoUpscale.compare.playFailed", { defaultValue: "Could not load the video: {error}", error: media.playError || "?" })}</p>
          ) : null}
        </>
      ) : null}
      {job.notes.length > 0 ? (
        <ul className="muted-text video-upscale-job__notes">
          {job.notes.map((note) => <li key={note}>{note}</li>)}
        </ul>
      ) : null}
    </div>
  );
}
