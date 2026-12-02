/**
 * Follow a backend status until it says it is done.
 *
 * One failed request is usually a blip, so polling carries on. After `maxFailures` failures in a row the backend is
 * taken to be gone: polling stops and `onGiveUp` runs so the caller can clear its "running" state and show the error.
 */

export const MAX_POLL_FAILURES = 5;

export interface FollowStatusOptions<T> {
  fetchStatus: () => Promise<T>;
  onStatus: (status: T) => void;
  /** True when the status is final and polling should stop. */
  isDone: (status: T) => boolean;
  onGiveUp: (error: unknown) => void;
  intervalMs: number;
  maxFailures?: number;
}

/** Starts polling and returns a function that stops it. */
export function followStatus<T>(options: FollowStatusOptions<T>): () => void {
  const { fetchStatus, onStatus, isDone, onGiveUp, intervalMs, maxFailures = MAX_POLL_FAILURES } = options;
  let failures = 0;
  let stopped = false;
  const timer = setInterval(() => {
    fetchStatus()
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
  }, intervalMs);
  function stop() {
    stopped = true;
    clearInterval(timer);
  }
  return stop;
}
