import { useEffect, useState } from "react";
import {
  getBenchmarkProgress,
  getConversionProgress,
  getImageGenerationProgress,
  getMusicProgress,
  getVideoGenerationProgress,
} from "../api";
import type { GenerationProgressSnapshot } from "../types";

const POLL_INTERVAL_MS = 500;
/** Music runs for tens of seconds and its phases are coarse, so it polls once a second. */
const MUSIC_POLL_INTERVAL_MS = 1000;

/** What the loop needs from the page: `restWhileHidden` leaves it out while the window is hidden. */
export interface FollowProgressOptions {
  read: () => Promise<GenerationProgressSnapshot>;
  onSnapshot: (snapshot: GenerationProgressSnapshot) => void;
  intervalMs: number;
  restWhileHidden: boolean;
}

/**
 * Reads the progress now and again `intervalMs` after each answer, until stopped. With `restWhileHidden` nothing is
 * asked while the window is hidden (D0277), and the first look after it shows again comes at once.
 */
export function followProgress({ read, onSnapshot, intervalMs, restWhileHidden }: FollowProgressOptions): () => void {
  const doc = restWhileHidden && typeof document !== "undefined" ? document : null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let stopped = false;
  let resting = false;

  const poll = async () => {
    if (doc?.visibilityState === "hidden") {
      resting = true;
      return;
    }
    try {
      const next = await read();
      if (!stopped) onSnapshot(next);
    } catch {
      // Transient network errors are common during a heavy generation —
      // the worker thread can pause Python's event loop just long enough
      // for a poll to fail. Silently keep the previous snapshot rather
      // than blanking the bar.
    }
    if (!stopped) timer = setTimeout(() => void poll(), intervalMs);
  };
  const onVisibility = () => {
    if (!resting || doc?.visibilityState === "hidden") return;
    resting = false;
    void poll();
  };

  doc?.addEventListener("visibilitychange", onVisibility);
  void poll();
  return () => {
    stopped = true;
    clearTimeout(timer);
    doc?.removeEventListener("visibilitychange", onVisibility);
  };
}

/**
 * Polls the backend's image / video / music / benchmark / conversion progress endpoint while a job is
 * in flight. The poll only runs while ``active`` is true so we don't pester
 * the backend in the idle case — the modal flips ``active`` on as soon as it
 * fires the generation request, and off again after the response lands.
 *
 * Returns ``null`` whenever the backend reports ``active: false`` so the
 * LiveProgress component knows to fall back to its time-based estimates.
 */
export function useGenerationProgress(
  kind: "image" | "video" | "music" | "benchmark" | "conversion",
  active: boolean,
  /** For a screen that only watches for a run it did not start: poll this slowly, and rest while the window is
   * hidden (PF-11). The person's own run is followed hidden or not. */
  watchIntervalMs?: number,
): GenerationProgressSnapshot | null {
  const [snapshot, setSnapshot] = useState<GenerationProgressSnapshot | null>(null);

  useEffect(() => {
    if (!active) {
      // Reset so the *next* run starts from a clean slate rather than
      // briefly flashing the previous run's last step.
      setSnapshot(null);
      return;
    }

    const read = {
      image: getImageGenerationProgress,
      video: getVideoGenerationProgress,
      music: getMusicProgress,
      benchmark: getBenchmarkProgress,
      conversion: getConversionProgress,
    }[kind];
    return followProgress({
      read,
      // A music request that waits behind another heavy job is not active yet but has a queue position to show.
      onSnapshot: (next) => setSnapshot(next.active || (kind === "music" && next.queue?.waiting) ? next : null),
      intervalMs: watchIntervalMs ?? (kind === "music" ? MUSIC_POLL_INTERVAL_MS : POLL_INTERVAL_MS),
      restWhileHidden: watchIntervalMs !== undefined,
    });
  }, [kind, active, watchIntervalMs]);

  return snapshot;
}
