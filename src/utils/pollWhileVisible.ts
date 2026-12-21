/**
 * D0277: background polling rests while the window is hidden (minimised, behind another window on some systems, or
 * on another desktop), so a backgrounded app costs no CPU or battery on requests nobody sees. When the window shows
 * again `tick` runs at once, so the screen is never more than one request behind, then on its timer as before.
 * Without a document (tests in Node) it simply polls.
 */
export function pollWhileVisible(tick: () => void, intervalMs: number): () => void {
  const doc = typeof document === "undefined" ? null : document;
  let timer: ReturnType<typeof setInterval> | undefined;
  const start = () => {
    if (timer === undefined) timer = setInterval(tick, intervalMs);
  };
  const pause = () => {
    if (timer !== undefined) clearInterval(timer);
    timer = undefined;
  };
  const onVisibility = () => {
    if (doc?.visibilityState === "hidden") {
      pause();
    } else if (timer === undefined) {
      tick();
      start();
    }
  };
  if (doc?.visibilityState !== "hidden") start();
  doc?.addEventListener("visibilitychange", onVisibility);
  return () => {
    pause();
    doc?.removeEventListener("visibilitychange", onVisibility);
  };
}
