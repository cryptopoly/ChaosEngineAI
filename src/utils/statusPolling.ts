/**
 * Follow a backend status until it says it is done.
 *
 * One failed request is usually a blip, so polling carries on. After `maxFailures` failures in a row the backend is
 * taken to be gone: polling stops and `onGiveUp` runs so the caller can clear its "running" state and show the error.
 * The next request waits for the answer to the last one, so one long stall counts as one failure, not as several.
 * While the window is hidden nothing is asked; the status is read at once when it shows again (D0277).
 */
import { pollWhileVisible } from "./pollWhileVisible";

export const MAX_POLL_FAILURES = 5;

export interface FollowStatusOptions<T> {
  fetchStatus: () => Promise<T>;
  onStatus: (status: T) => void;
  /** True when the status is final and polling should stop. */
  isDone: (status: T) => boolean;
  onGiveUp: (error: unknown) => void;
  intervalMs: number;
  maxFailures?: number;
  /** Ask now as well, not only after the first interval. */
  atOnce?: boolean;
}

/** Starts polling and returns a function that stops it. */
export function followStatus<T>(options: FollowStatusOptions<T>): () => void {
  const { fetchStatus, onStatus, isDone, onGiveUp, intervalMs, maxFailures = MAX_POLL_FAILURES, atOnce } = options;
  let failures = 0;
  let stopped = false;
  let asking = false;
  const ask = () => {
    if (asking) return;
    asking = true;
    fetchStatus()
      .finally(() => {
        asking = false;
      })
      .then((next) => {
        if (stopped) return;
        failures = 0;
        onStatus(next);
        if (isDone(next)) stop();
      })
      .catch((error: unknown) => {
        if (stopped) return;
        failures += 1;
        if (failures < maxFailures) return;
        stop();
        onGiveUp(error);
      });
  };
  const stopPolling = pollWhileVisible(ask, intervalMs);
  if (atOnce) ask();
  function stop() {
    stopped = true;
    stopPolling();
  }
  return stop;
}
