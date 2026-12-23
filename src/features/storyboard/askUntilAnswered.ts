/**
 * One request of a film's figures, made shortly after what it depends on changed (debounced), and made again when it
 * failed: a busy backend runs into the time limit, and without this its figure stayed unknown until the project changed.
 */
export const ESTIMATE_DEBOUNCE_MS = 400;

/** The pauses before a request that failed is made again; the last one repeats while the page is open and in view. */
export const RETRY_MS = [5000, 15000, 60000];

/** `ask` makes the request and says whether it was answered; `tries` counts the ones before it. `wait`: before the first.
 * Returns what stops it. */
export function askUntilAnswered(ask: (tries: number) => Promise<boolean>, wait = ESTIMATE_DEBOUNCE_MS): () => void {
  let live = true;
  const hidden = () => typeof document !== "undefined" && document.visibilityState === "hidden";
  const run = (tries: number) => void ask(tries).then((answered) => {
    if (live && !answered) later(tries + 1);
  });
  const later = (tries: number) => {
    timer = setTimeout(() => (hidden() ? later(tries) : run(tries)), RETRY_MS[Math.min(tries, RETRY_MS.length) - 1]);
  };
  let timer = setTimeout(() => run(0), wait);
  return () => {
    live = false;
    clearTimeout(timer);
  };
}
