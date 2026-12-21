/**
 * A gallery or library that is on screen shows what the backend has now: its list is read when it opens and
 * again each time a heavy job (an image, a clip, music, speech) has finished, whoever started it. Without
 * this, a picture the project lead or an agent made was on disk but missing from the gallery until the app
 * was started again (B1463). Only the count of finished jobs is polled, never the list itself.
 */
import { useEffect, useRef } from "react";
import { getFinishedJobCount } from "../api";
import { pollWhileVisible } from "../utils/pollWhileVisible";

const INTERVAL_MS = 3000;

export interface WatchFinishedJobs {
  refresh: () => Promise<unknown> | void;
  /** False when the screen reads its own list on opening. */
  onOpen?: boolean;
  readFinished?: () => Promise<number>;
  intervalMs?: number;
}

/** Starts the watch and returns the function that stops it. */
export function watchFinishedJobs({ refresh, onOpen = true, readFinished = getFinishedJobCount, intervalMs = INTERVAL_MS }: WatchFinishedJobs): () => void {
  let seen: number | null = null;
  let stopped = false;
  const check = async () => {
    try {
      const finished = await readFinished();
      if (stopped) return;
      if (seen !== null && finished !== seen) void refresh();
      seen = finished;
    } catch {
      // The backend did not answer: the next tick asks again.
    }
  };
  if (onOpen) void refresh();
  void check();
  // Rests while the window is hidden; checks at once when it shows again (D0277).
  const stopPolling = pollWhileVisible(() => void check(), intervalMs);
  return () => {
    stopped = true;
    stopPolling();
  };
}

export function useRefreshWhileOpen(open: boolean, refresh: () => Promise<unknown> | void, options: { onOpen?: boolean } = {}): void {
  const latest = useRef(refresh);
  latest.current = refresh;
  const onOpen = options.onOpen ?? true;
  useEffect(() => {
    if (!open) return undefined;
    return watchFinishedJobs({ refresh: () => latest.current(), onOpen });
  }, [open, onOpen]);
}
