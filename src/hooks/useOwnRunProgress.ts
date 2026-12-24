import { useEffect, useRef } from "react";
import type { GenerationProgressSnapshot } from "../types";
import type { OwnRunKind } from "../utils/ownRun";
import { useGenerationProgress } from "./useGenerationProgress";

/** The page's clock and the backend's differ by this much at most on one computer. */
const CLOCK_SLACK_MS = 2000;

/**
 * What a run started here at ``startedAt`` may show of the backend's progress, which is that of whatever job of this
 * kind is running (IMG-14). ``running``: this run was seen at work before. While it waits for its turn only its place in
 * the queue is its own; a job that began before it was asked for is another one's.
 */
export function ownRunView(
  snapshot: GenerationProgressSnapshot | null,
  startedAt: number | null,
  runId: string | null,
  running: boolean,
): { view: GenerationProgressSnapshot | null; running: boolean } {
  if (!snapshot || startedAt === null) return { view: null, running };
  // A backend that names the run at work leaves nothing to guess; a film's or an agent's has no name (null).
  const named = snapshot.active && snapshot.runId !== undefined && runId !== null;
  const waiting = Boolean(snapshot.queue?.waiting);
  const mine = named
    ? snapshot.runId === runId
    : running || (snapshot.active && !waiting && snapshot.startedAt * 1000 >= startedAt - CLOCK_SLACK_MS);
  if (mine) return { view: { ...snapshot, queue: undefined }, running: true };
  return { view: waiting ? { ...snapshot, active: false, thumbnail: null } : null, running: false };
}

/** The progress of a run this page started, for its dialog. */
export function useOwnRunProgress(kind: OwnRunKind, startedAt: number | null, runId: string | null): GenerationProgressSnapshot | null {
  const snapshot = useGenerationProgress(kind, startedAt !== null);
  const running = useRef(false);
  useEffect(() => {
    running.current = false;
  }, [startedAt]);
  const shown = ownRunView(snapshot, startedAt, runId, running.current);
  useEffect(() => {
    if (shown.running) running.current = true;
  });
  return shown.view;
}
