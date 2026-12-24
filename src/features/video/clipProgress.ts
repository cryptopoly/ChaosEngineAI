/**
 * What a running clip shows of its steps: the time left, measured from the steps it has finished (VID-19), and one line
 * for the page under the dialog (VID-16). The dialog already follows the run; it puts the line here, so nothing asks
 * the backend a second time.
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import { formatDuration } from "../../components/RunEstimateStrip";
import type { GenerationProgressSnapshot } from "../../types";

type TFn = (key: string, options: Record<string, unknown>) => string;

/** Finished steps and when each was seen, in the backend's seconds; the last few, as later steps can be slower. */
export type StepMarks = Array<{ step: number; at: number }>;
const MARKS = 4;
const NONE: StepMarks = [];

/** The marks with this answer added. A counter that starts again (the next take) starts anew. */
export function markStep(marks: StepMarks, progress: GenerationProgressSnapshot | null): StepMarks {
  if (!progress?.active || progress.phase !== "diffusing" || progress.step < 1) return NONE;
  const last = marks[marks.length - 1];
  if (last?.step === progress.step) return marks;
  const mark = { step: progress.step, at: progress.updatedAt };
  return last && last.step < mark.step ? [...marks, mark].slice(-MARKS) : [mark];
}

/** Seconds until the last step ends, or null before the second step or with none left. */
export function stepSecondsLeft(marks: StepMarks, progress: GenerationProgressSnapshot | null): number | null {
  if (!progress || marks.length < 2) return null;
  const [first, last] = [marks[0], marks[marks.length - 1]];
  const each = (last.at - first.at) / (last.step - first.step);
  const steps = progress.totalSteps - last.step;
  // The step at work counts down too, but a slow one never takes time off the steps behind it.
  const since = Math.min(each, Math.max(0, progress.startedAt + progress.elapsedSeconds - last.at));
  const left = each * steps - since;
  return left > 0 ? left : null;
}

export function useStepSecondsLeft(progress: GenerationProgressSnapshot | null): number | null {
  const [marks, setMarks] = useState<StepMarks>(NONE);
  useEffect(() => setMarks((now) => markStep(now, progress)), [progress]);
  return stepSecondsLeft(marks, progress);
}

/** To five seconds under a minute, else to the minute: a measured pace is no more exact than that. */
function rough(seconds: number): number {
  return seconds < 58 ? Math.max(5, Math.round(seconds / 5) * 5) : Math.round(seconds / 60) * 60;
}

/** "about 2 min left"; a lip-sync run of several takes says that this is one take's time. */
export function timeLeftText(t: TFn, seconds: number | null, message: string | undefined): string | null {
  if (seconds === null) return null;
  const time = formatDuration(t, rough(seconds));
  const take = /^Take (\d+) of (\d+)/.exec(message ?? "");
  return take
    ? t("clipsPage.timeLeftTake", { defaultValue: "about {time} left in take {take} of {takes}", time, take: take[1], takes: take[2] })
    : t("board.pause.timeLeft", { defaultValue: "about {time} left", time });
}

/** The phase, the step and the time left on one line, or its place in the queue; null while the backend has said nothing of the run yet. */
export function clipProgressLine(t: TFn, progress: GenerationProgressSnapshot | null, frames: number, timeLeft: string | null): string | null {
  if (progress?.queue?.waiting) {
    return progress.queue.agentAhead
      ? t("common:liveProgress.waitingForAgent", { defaultValue: "Waiting for an agent job to finish" })
      : t("common:liveProgress.waitingInQueue", { defaultValue: "Waiting for another job to finish (position {position})", position: progress.queue.position });
  }
  if (!progress?.active) return null;
  const phase = {
    loading: () => t("video.modal.phaseLoading", { defaultValue: "Loading model into memory" }),
    encoding: () => t("video.modal.phaseEncoding", { defaultValue: "Encoding prompt" }),
    diffusing: () => t("video.modal.phaseDiffusing", { count: frames, defaultValue: "Diffusing {count, plural, one {# frame} other {# frames}}" }),
    decoding: () => t("video.modal.phaseEncodingMp4", { defaultValue: "Encoding mp4" }),
    saving: () => t("video.modal.phaseSaving", { defaultValue: "Saving to gallery" }),
  }[progress.phase as string];
  if (!phase) return null;
  const step = progress.phase === "diffusing" && progress.totalSteps > 0
    ? t("runningElsewhere.step", { defaultValue: "step {step} of {total}", step: progress.step, total: progress.totalSteps })
    : null;
  return [phase(), step, step && timeLeft].filter(Boolean).join(" · ");
}

let line: string | null = null;
const listeners = new Set<() => void>();

function say(next: string | null) {
  if (line === next) return;
  line = next;
  for (const listener of listeners) listener();
}

/** For the dialog: what the page may show of the run. */
export function useSayClipProgress(next: string | null) {
  useEffect(() => say(next), [next]);
  useEffect(() => () => say(null), []);
}

/** For the page: the line of the run at work, null without one. */
export function useClipProgress(): string | null {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    () => line,
    () => line,
  );
}
