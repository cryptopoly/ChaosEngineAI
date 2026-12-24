import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { cancelImageGeneration, cancelVideoGeneration } from "../api";
import { useFocusHandOn } from "../hooks/useFocusHandOn";
import { useGenerationProgress } from "../hooks/useGenerationProgress";
import type { GenerationProgressSnapshot } from "../types";
import { endOwnRun, ownRunId, watchedRunEnded } from "../utils/ownRun";

const WATCH_INTERVAL_MS = 2000;

/**
 * Whose run a screen has found, when `own` is the last run this browser started and saw no end of: "own" at work, "waiting"
 * for its turn, or another's. A backend that does not name the run at work leaves it to Cancel, which stops only a
 * Studio's own runs.
 */
export function foundRun(snapshot: GenerationProgressSnapshot | null, own: string | null): "own" | "waiting" | "other" | null {
  if (!snapshot) return null;
  if (own && snapshot.active && snapshot.runId === own) return "own";
  if (own && snapshot.queue?.waiting && (snapshot.queue.runId === undefined || snapshot.queue.runId === own)) return "waiting";
  if (!snapshot.active) return null;
  return own && snapshot.runId === undefined ? "own" : "other";
}

/**
 * A run this screen did not start (a Storyboard batch, an agent, another window), or its own from before the page was
 * loaded again, still holds the model and the GPU. Say so, with the step it is on, instead of showing an idle studio; the
 * person's own has Cancel. Hidden while this screen runs its own job. When it ends the hooks read what it made.
 */
export function RunningElsewhere({ kind, ownRunActive, className = "" }: { kind: "image" | "video"; ownRunActive: boolean; className?: string }) {
  const { t } = useTranslation("studio");
  const snapshot = useGenerationProgress(kind, !ownRunActive, WATCH_INTERVAL_MS);
  const [cancelling, setCancelling] = useState(false);
  /** Cancel found nothing of this browser's to stop: a film or an agent has the run. */
  const [notOwn, setNotOwn] = useState(false);
  const cancelButton = useFocusHandOn();
  const found = ownRunActive ? null : foundRun(snapshot, ownRunId(kind));
  /** The job at work; the next one of a batch starts between two looks. */
  const run = !ownRunActive && snapshot?.active ? snapshot.startedAt : null;

  // It may have ended while the person was on another screen.
  useEffect(() => {
    if (!ownRunActive && ownRunId(kind)) watchedRunEnded(kind);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind]);
  const ownId = found === "own" ? ownRunId(kind) : null;
  const before = useRef<{ run: number; own: string | null } | null>(null);
  useEffect(() => {
    const was = before.current;
    before.current = run === null ? null : { run, own: ownId };
    if (was?.run === run) return;
    setCancelling(false);
    setNotOwn(false);
    if (ownRunActive || !was) return;
    endOwnRun(kind, was.own);
    watchedRunEnded(kind);
  }, [kind, run, ownId, ownRunActive]);
  if (!snapshot || !found) return null;

  const waiting = found === "waiting";
  async function cancel() {
    if (cancelling) return;
    const id = ownRunId(kind);
    setCancelling(true);
    try {
      const { cancelled } = await (kind === "image" ? cancelImageGeneration(id) : cancelVideoGeneration(id));
      if (cancelled && !waiting) return; // it stops at its next step
      endOwnRun(kind, id);
      setNotOwn(!cancelled);
    } catch {
      // It can be pressed again.
    }
    setCancelling(false);
  }

  const hasSteps = snapshot.totalSteps > 0 && (snapshot.phase === "diffusing" || snapshot.phase === "compose");
  const what = snapshot.runLabel ?? (kind === "image" ? t("runningElsewhere.image", { defaultValue: "An image" }) : t("runningElsewhere.video", { defaultValue: "A video" }));
  const minutes = Math.floor(snapshot.elapsedSeconds / 60);
  const seconds = Math.floor(snapshot.elapsedSeconds % 60);
  return (
    <div className={`running-elsewhere ${className}`.trim()} role="status" aria-live="polite">
      <strong>
        {waiting
          ? t("picturePages.run.waiting", { defaultValue: "Waiting for its turn" })
          : t("runningElsewhere.title", { defaultValue: "Generating now" })}
      </strong>
      <span>
        {waiting ? (
          snapshot.queue?.agentAhead
            ? t("common:liveProgress.waitingForAgent", { defaultValue: "Waiting for an agent job to finish" })
            : t("common:liveProgress.waitingInQueue", {
                defaultValue: "Waiting for another job to finish (position {position})",
                position: snapshot.queue?.position ?? 1,
              })
        ) : (
          <>
            {what}
            {" · "}
            {snapshot.message || snapshot.phase}
            {hasSteps ? ` · ${t("runningElsewhere.step", { defaultValue: "step {step} of {total}", step: snapshot.step, total: snapshot.totalSteps })}` : ""}
            {" · "}
            {t("runningElsewhere.elapsed", { defaultValue: "{minutes} min {seconds} s elapsed", minutes, seconds })}
          </>
        )}
      </span>
      {hasSteps && !waiting ? <progress max={snapshot.totalSteps} value={snapshot.step} aria-hidden="true" /> : null}
      <span className="running-elsewhere__hint">
        {notOwn
          ? t("picturePages.run.notOwn", { defaultValue: "A film or an agent started this one: stop it there." })
          : waiting || (found === "own" && snapshot.runId)
            ? t("picturePages.run.own", { defaultValue: "Started before this page was opened. When it is done, the result is saved to the Gallery." })
            : t("runningElsewhere.hint", { defaultValue: "Started before this page was opened, or from another screen, such as a film's batch. Wait for it to finish before starting another." })}
      </span>
      {(found === "own" && !notOwn) || waiting ? (
        <button ref={cancelButton} type="button" className="secondary-button danger-button" aria-disabled={cancelling} onClick={() => void cancel()}>
          {cancelling
            ? t("image.modal.cancelling", { defaultValue: "Cancelling..." })
            : t("image.modal.cancelGeneration", { defaultValue: "Cancel generation" })}
        </button>
      ) : null}
    </div>
  );
}
