/** How the read of a gallery's list stands. A list that was read once stays "ready": a later read that fails in the
 * background must not take away what the gallery shows. */
export type OutputsLoad = "loading" | "ready" | "failed";

export const loadStarted = (now: OutputsLoad): OutputsLoad => (now === "failed" ? "loading" : now);
export const loadFailed = (now: OutputsLoad): OutputsLoad => (now === "ready" ? now : "failed");
