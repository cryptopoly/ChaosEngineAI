/**
 * The sticky bar while a batch runs: where it is, Pause (stops after the step in progress and keeps the rest, S-M2)
 * and one Cancel for the whole batch. A variations run counts its pictures or clips ("Picture 2 of 4"), and runs
 * waiting their turn behind it are counted ("1 more run waiting"), with a button that cancels them. While "Do the
 * rest" holds the project the bar has no buttons (ST-3): that run would start the work again, so its own Stop, on the
 * run's card, is the one way to stop.
 */
import { useTranslation } from "react-i18next";
import { JobProgressLine } from "../../components/JobProgressLine";
import type { JobProgress, StoryboardBatchRecord } from "../../types";
import { useLeadHold, useRunKeepsBatch } from "./lead/LeadHold";
import { batchProgress, isVariationBatch, type BatchProgress } from "./storyboardLogic";
import { variationStepName } from "./variations/variationsLogic";
import "./pause.css";
import "./quality.css";

type TFn = (key: string, options: Record<string, unknown>) => string;

/** What a run makes: pictures, clips, or both (pictures first). Its bar and its strip are named by it (review M3). */
export function batchKinds(batch: Pick<StoryboardBatchRecord, "results">): "pictures" | "clips" | "both" {
  const stills = batch.results.some((r) => r.kind === "still");
  const clips = batch.results.some((r) => r.kind === "clip");
  return stills && clips ? "both" : stills ? "pictures" : "clips";
}

/** The step a run belongs to: Pictures while it has pictures left to make, else Clips (as `stages.py`). */
export function batchStep(batch: Pick<StoryboardBatchRecord, "results">): "pictures" | "clips" {
  const open = batch.results.filter((r) => r.state === "queued" || r.state === "running");
  const kinds = open.length > 0 ? open : batch.results;
  return kinds.some((r) => r.kind === "still") ? "pictures" : "clips";
}

/** The run's title in the steps' words (review M3): Making pictures, Making clips, Making variations. */
export function batchTitle(t: TFn, batch: StoryboardBatchRecord): string {
  if (isVariationBatch(batch)) return t("board.batch.titleVariations", { defaultValue: "Making variations" });
  const kinds = batchKinds(batch);
  return kinds === "pictures"
    ? t("flow.run.makingPictures", { defaultValue: "Making pictures" })
    : kinds === "clips"
      ? t("flow.run.makingClips", { defaultValue: "Making clips" })
      : t("flow.run.makingBoth", { defaultValue: "Making pictures and clips" });
}

/**
 * "Shot 3 of 8 · pictures, then clips"; a variations run: "Shot 2 of 3 · Picture 2 of 4", each shot's variations
 * counted on their own, as its card and its Variations panel count them. Pure so the wording is tested.
 */
export function batchProgressText(t: TFn, progress: BatchProgress): string {
  if (progress.variation) {
    const n = progress.variationNumber ?? Math.min(progress.total, progress.done + 1);
    const total = progress.variationTotal ?? progress.total;
    const step = variationStepName(t, progress.kind === "stills" ? "still" : "clip", n, total);
    if (progress.shotCount < 2) return step;
    return `${t("board.batch.shotOf", { defaultValue: "Shot {n} of {total}", n: progress.shotNumber, total: progress.shotCount })} · ${step}`;
  }
  const kind =
    progress.kind === "stills"
      ? t("flow.run.kind.pictures", { defaultValue: "pictures" })
      : t("board.batch.kind.clips", { defaultValue: "clips" });
  const head = t("board.batch.shotOf", {
    defaultValue: "Shot {n} of {total}",
    n: progress.shotNumber,
    total: progress.shotCount,
  });
  const phase =
    progress.kind === "stills" && progress.thenClips
      ? t("flow.run.picturesThenClips", { defaultValue: "pictures, then clips" })
      : kind;
  return `${head} · ${phase}`;
}

export function BatchBar({
  batch,
  progress: live = null,
  onCancel,
  onPause,
  pausing = false,
  waiting = 0,
  onCancelWaiting,
}: {
  batch: StoryboardBatchRecord;
  /** Live progress from the backend: "clip 2 of 4", elapsed, time left timed on this machine. */
  progress?: JobProgress | null;
  onCancel: () => void;
  /** Left out, there is no Pause button. */
  onPause?: () => void;
  /** Pause was pressed: the step in progress finishes first. */
  pausing?: boolean;
  /** Runs waiting for this one to end. */
  waiting?: number;
  /** Cancel the runs waiting behind this one; left out, there is no button for it. */
  onCancelWaiting?: () => void;
}) {
  const { t } = useTranslation("studio");
  const kept = useRunKeepsBatch();
  const held = useLeadHold() !== null || kept;
  const progress = batchProgress(batch);
  const total = progress?.total ?? 0;
  const done = progress?.done ?? 0;
  // A shot that failed while the run goes on: say so here, the card has the reason and the one button that helps.
  const failedShots = new Set(batch.results.filter((r) => r.state === "failed").map((r) => r.shotId)).size;
  return (
    <div className="batch-bar" role="status" aria-live="polite">
      <div className="batch-bar__text">
        <strong>{batchTitle(t as unknown as TFn, batch)}</strong>
        <span>{progress ? batchProgressText(t as unknown as TFn, progress) : t("board.batch.starting", { defaultValue: "Starting…" })}</span>
        {progress ? (
          <span className="batch-bar__count">
            {t("board.batch.count", { defaultValue: "{done} of {total} done", done, total })}
          </span>
        ) : null}
      </div>
      <JobProgressLine progress={live} running startedAt={batch.createdAt ? batch.createdAt * 1000 : null} />
      <progress className="batch-bar__meter" max={Math.max(1, total)} value={done} aria-hidden="true" />
      {waiting > 0 ? (
        <p className="batch-bar__count batch-bar__waiting">
          {t("board.batch.waiting", {
            defaultValue: "{n, plural, one {# more run waiting} other {# more runs waiting}}",
            n: waiting,
          })}
        </p>
      ) : null}
      {failedShots > 0 && isVariationBatch(batch) ? (
        <p className="batch-bar__failed">
          {t("board.batch.failedVariations", {
            defaultValue: "{n, plural, one {# variation did not render. The shot's Variations panel says why.} other {# variations did not render. The Variations panel of each shot says why.}}",
            n: batch.results.filter((r) => r.state === "failed").length,
          })}
        </p>
      ) : failedShots > 0 ? (
        <p className="batch-bar__failed">
          {t("board.batch.failedSoFar", {
            defaultValue: "{n, plural, one {# shot did not render. Its card says why and what to do.} other {# shots did not render. Their cards say why and what to do.}}",
            n: failedShots,
          })}
        </p>
      ) : null}
      {held ? null : (
        <div className="batch-bar__actions">
          {onPause ? (
            <button
              type="button"
              className="secondary-button"
              disabled={pausing}
              title={t("board.pause.pauseTitle", { defaultValue: "Stops after the step in progress. The rest waits, also across a restart, until you resume." })}
              onClick={onPause}
            >
              {pausing ? t("board.pause.pausing", { defaultValue: "Pausing after this step…" }) : t("board.pause.pause", { defaultValue: "Pause" })}
            </button>
          ) : null}
          <button type="button" className="secondary-button" title={t("flow.run.stopTitle", { defaultValue: "Stops the run. What is made stays; the rest is not made." })} onClick={onCancel}>
            {t("flow.run.stop", { defaultValue: "Stop the rest" })}
          </button>
          {waiting > 0 && onCancelWaiting ? (
            <button
              type="button"
              className="secondary-button"
              title={t("board.batch.cancelWaitingTitle", { defaultValue: "The run being made goes on. The runs waiting behind it are dropped." })}
              onClick={onCancelWaiting}
            >
              {t("board.batch.cancelWaiting", {
                defaultValue: "{n, plural, one {Cancel the waiting run} other {Cancel the # waiting runs}}",
                n: waiting,
              })}
            </button>
          ) : null}
        </div>
      )}
    </div>
  );
}
