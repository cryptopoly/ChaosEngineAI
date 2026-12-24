/**
 * The identity of the run a Studio mode has in flight: its id for the request and for Cancel, its own progress, and the
 * run this window started before the page was loaded again, which is looked for once and then followed to its end.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { cancelMusicGeneration, getMusicLibrary, getMusicProgress } from "../api";
import { beginRun, endRuns, keptRuns, ownRunView, type MusicRun, type MusicRunMode } from "../features/music/musicRun";
import type { MusicLibraryItem, MusicProgressSnapshot } from "../types";
import { followProgress, useGenerationProgress } from "./useGenerationProgress";

/** How a run that was found again ended: what it saved (nothing when it was cancelled or its track could not be saved),
 * or null when it failed. */
export type FoundRunEnd = { items: MusicLibraryItem[]; cancelled: boolean } | null;

export interface UseMusicRunInput {
  mode: MusicRunMode;
  backendOnline: boolean;
  running: boolean;
  onFound: (run: MusicRun) => void;
  onEnd: (end: FoundRunEnd) => void;
}

/** What is known of the run that is followed: it was at work, and it did not start before `since` (seconds). */
interface Seen {
  atWork: boolean;
  since: number;
}

/** Its request went with the page before, so the Library tells: the Studio's own items of this kind whose making began
 * since then (`createdAt` is in whole seconds, so with two to spare). A run that was cancelled while it waited made none. */
async function howItEnded(mode: MusicRunMode, { atWork, since }: Seen, cancelled: boolean): Promise<FoundRunEnd> {
  if (cancelled && !atWork) return { items: [], cancelled };
  const kind = mode === "sounds" ? "sound" : "track";
  const mine = (item: MusicLibraryItem) =>
    item.kind === kind && (item.source ?? "ui") === "ui" && item.createdAt + 2 - (item.jobSeconds ?? 0) >= since;
  const { items, unsaved = [] } = await getMusicLibrary();
  const made = items.filter(mine);
  if (made.length > 0 || unsaved.some(mine)) return { items: made, cancelled: false };
  return cancelled ? { items: [], cancelled } : null;
}

export function useMusicRun({ mode, backendOnline, running, onFound, onEnd }: UseMusicRunInput) {
  const [run, setRun] = useState<MusicRun | null>(null);
  /** The run found again after a reload, and its progress; null for one started by this page. */
  const [found, setFound] = useState<{ id: string; snapshot: MusicProgressSnapshot } | null>(null);
  const live = useGenerationProgress("music", running && !found);
  const progress = running && run ? ownRunView(found ? found.snapshot : live, run.id) : null;

  const handlers = useRef({ onFound, onEnd });
  handlers.current = { onFound, onEnd };
  const current = useRef<MusicRun | null>(null);
  const follows = useRef(false);
  const cancelAsked = useRef(false);
  const seen = useRef<Seen>({ atWork: false, since: 0 });

  const take = useCallback((next: MusicRun | null, followed: boolean) => {
    current.current = next;
    follows.current = followed;
    setRun(next);
  }, []);

  /** A run this page starts now: its id goes with the request. */
  const begin = useCallback(
    (at: number): string => {
      const next = beginRun(mode, at);
      cancelAsked.current = false;
      setFound(null);
      take(next, false);
      return next.id;
    },
    [mode, take],
  );

  /** The request of this run has its answer. `lost`: none came, and the backend may still be at it. */
  const over = useCallback(
    (id: string, lost = false) => {
      if (!lost) endRuns([id]);
      take(null, false);
    },
    [take],
  );

  const cancel = useCallback(async () => {
    cancelAsked.current = true;
    try {
      await cancelMusicGeneration(current.current?.id);
    } catch {
      // The run itself reports its end; a failed cancel call changes nothing.
    }
  }, []);

  // One look when the backend is there, and only where a run is kept; then the run is followed as its own page would.
  useEffect(() => {
    if (!backendOnline || (current.current && !follows.current)) return undefined;
    const kept = keptRuns(mode);
    if (kept.length === 0 && !current.current) return undefined;
    const stop = followProgress({
      read: getMusicProgress,
      intervalMs: 1000,
      restWhileHidden: false,
      onSnapshot: (snapshot) => {
        // The person started a run meanwhile: that one is the page's.
        if (current.current && !follows.current) return stop();
        const waiting = Boolean(snapshot.queue?.waiting);
        let mine = current.current;
        if (!mine) {
          mine = kept.find((entry) => entry.id === snapshot.runId || entry.id === snapshot.queue?.runId) ?? null;
          if (!mine) {
            // Behind another window's waiting run it is not named yet. With nobody waiting, those runs are over.
            if (waiting) return undefined;
            endRuns(kept.map((entry) => entry.id));
            return stop();
          }
          cancelAsked.current = false;
          seen.current = { atWork: false, since: mine.at / 1000 };
          take(mine, true);
          handlers.current.onFound(mine);
        }
        if (snapshot.runId === mine.id) {
          seen.current.atWork = true;
          if (snapshot.active) {
            seen.current.since = snapshot.startedAt;
            if (snapshot.cancelRequested) cancelAsked.current = true;
          }
          return setFound({ id: mine.id, snapshot });
        }
        if (!seen.current.atWork && waiting) {
          if (snapshot.queue?.runId === mine.id) seen.current.since = Date.now() / 1000;
          return setFound({ id: mine.id, snapshot });
        }
        stop();
        const { id } = mine;
        void howItEnded(mode, seen.current, cancelAsked.current)
          .catch(() => null)
          .then((end) => {
            endRuns([id]);
            take(null, false);
            setFound(null);
            handlers.current.onEnd(end);
          });
        return undefined;
      },
    });
    return stop;
  }, [backendOnline, mode, take]);

  return { progress, begin, over, cancel };
}
