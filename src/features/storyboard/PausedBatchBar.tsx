/**
 * The batch bar of a paused batch (S-M2, on the S-M1 durable queue): it stopped between two steps, by Pause or
 * because the app closed while it ran, and keeps its remaining steps. It says why it paused, the steps done and
 * left and the time left when there is a basis, with Resume (primary) and Cancel.
 */
import { useTranslation } from "react-i18next";
import { formatDuration } from "../../components/RunEstimateStrip";
import type { JobProgress, StoryboardBatchRecord, StoryboardPausedProgress } from "../../types";
import { batchKinds } from "./BatchBar";
import { isVariationBatch } from "./storyboardLogic";
import "./pause.css";

type TFn = (key: string, options: Record<string, unknown>) => string;

/** The bar data of a paused batch, when the progress the backend sent is one. */
export function pausedProgressOf(progress: JobProgress | StoryboardPausedProgress | null | undefined): StoryboardPausedProgress | null {
  return progress && (progress as StoryboardPausedProgress).paused === true ? (progress as StoryboardPausedProgress) : null;
}

/** Steps done and left from the record alone, for the moment before the bar data arrives. */
export function pausedCounts(batch: StoryboardBatchRecord, progress: StoryboardPausedProgress | null): { done: number; left: number; total: number } {
  if (progress) return { done: progress.step, left: progress.remainingSteps, total: progress.totalSteps };
  const counted = batch.results.filter((r) => r.state !== "skipped");
  const left = counted.filter((r) => r.state === "queued" || r.state === "running").length;
  const done = counted.filter((r) => r.state === "done" || r.state === "failed").length;
  return { done, left, total: done + left };
}

/** The reason line: a restart says Resume carries on; a Pause says where it stopped. Pure so the words are tested. */
export function pausedReasonText(t: TFn, reason: StoryboardBatchRecord["pauseReason"]): string {
  return reason === "restart"
    ? t("board.pause.reasonRestart", { defaultValue: "Paused when the app closed; Resume carries on." })
    : t("board.pause.reasonUser", { defaultValue: "Paused after a finished step; Resume carries on with the next one." });
}

/** "Clips paused", "Pictures paused", "Variations paused": the bar names what it makes (review M2, M3). */
export function pausedTitle(t: TFn, batch: StoryboardBatchRecord): string {
  if (isVariationBatch(batch)) return t("flow.run.pausedVariations", { defaultValue: "Variations paused" });
  const kinds = batchKinds(batch);
  return kinds === "pictures"
    ? t("flow.run.pausedPictures", { defaultValue: "Pictures paused" })
    : kinds === "clips"
      ? t("flow.run.pausedClips", { defaultValue: "Clips paused" })
      : t("flow.run.pausedBoth", { defaultValue: "Pictures and clips paused" });
}

/** "3 of 7 clips made, 4 to make": in the run's own words when it makes one kind, else in steps. */
export function pausedCountText(t: TFn, batch: StoryboardBatchRecord, counts: { done: number; left: number; total: number }): string {
  const { done, left, total } = counts;
  const kinds = batchKinds(batch);
  if (kinds === "pictures") return t("flow.run.pausedPicturesCount", { defaultValue: "{done} of {total} pictures made, {left} to make", done, total, left });
  if (kinds === "clips") return t("flow.run.pausedClipsCount", { defaultValue: "{done} of {total} clips made, {left} to make", done, total, left });
  return t("board.pause.steps", { defaultValue: "{done} of {total} steps done, {left, plural, one {# left} other {# left}}", done, total, left });
}

export function PausedBatchBar({
  batch,
  progress: raw = null,
  busy = false,
  hold = null,
  lost = false,
  onResume,
  onCancel,
}: {
  batch: StoryboardBatchRecord;
  progress?: JobProgress | StoryboardPausedProgress | null;
  busy?: boolean;
  /** Why Resume is off: the lead holds the project. */
  hold?: string | null;
  /** The files of the shots it has left are gone (`runLostFiles`): there is nothing to resume, only a run to clear. */
  lost?: boolean;
  onResume: () => void;
  onCancel: () => void;
}) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const progress = pausedProgressOf(raw);
  const { done, left, total } = pausedCounts(batch, progress);
  const eta = progress?.etaSeconds ?? null;
  const reason = progress?.pauseReason ?? batch.pauseReason ?? null;
  return (
    <div className="batch-bar batch-bar--paused" role="status" aria-live="polite">
      <div className="batch-bar__text">
        <strong>{pausedTitle(tf, batch)}</strong>
        <span>
          {lost
            ? t("flow.run.lost", { defaultValue: "The files of its shots cannot be found, so it cannot go on. Bring the files back, or clear it and make them again on each shot." })
            : pausedReasonText(tf, reason)}
        </span>
        <span className="batch-bar__count">
          {pausedCountText(tf, batch, { done, left, total })}
          {eta != null && !lost
            ? ` · ${t("board.pause.timeLeft", { defaultValue: "about {time} left", time: formatDuration(tf, eta) })}`
            : ""}
        </span>
      </div>
      <progress className="batch-bar__meter" max={Math.max(1, total)} value={done} aria-hidden="true" />
      {lost ? (
        <div className="batch-bar__actions">
          <button type="button" className="secondary-button" disabled={busy} title={t("flow.run.clearTitle", { defaultValue: "Removes this run. What is made stays." })} onClick={onCancel}>
            {t("flow.run.clear", { defaultValue: "Clear" })}
          </button>
        </div>
      ) : (
      <div className="batch-bar__actions">
        <button type="button" className="primary-button" disabled={busy || left === 0 || hold !== null} title={hold ?? undefined} onClick={onResume}>
          {t("board.pause.resume", { defaultValue: "Resume" })}
        </button>
        <button type="button" className="secondary-button" disabled={busy} title={t("flow.run.stopTitle", { defaultValue: "Stops the run. What is made stays; the rest is not made." })} onClick={onCancel}>
          {t("flow.run.stop", { defaultValue: "Stop the rest" })}
        </button>
      </div>
      )}
    </div>
  );
}
