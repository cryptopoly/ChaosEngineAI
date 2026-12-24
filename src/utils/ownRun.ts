/**
 * The picture or clip run this browser started. Every run has an id of the page's own, sent with the request and with
 * Cancel, so Cancel stops that run and no other. It is kept until the run ends: a page that is loaded again in the middle
 * of a run still knows that the run is the person's own.
 */
export type OwnRunKind = "image" | "video";

const keyOf = (kind: OwnRunKind) => `chaosengine.${kind}Run.v1`;

/** The run started here that has not ended as far as this browser knows. */
export function ownRunId(kind: OwnRunKind): string | null {
  try {
    return window.localStorage.getItem(keyOf(kind));
  } catch {
    return null;
  }
}

/** A new run's id, kept from now on. Not ``crypto.randomUUID``, which a page opened over plain http lacks. */
export function beginOwnRun(kind: OwnRunKind): string {
  const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16).padStart(8, "0")).join("");
  try {
    window.localStorage.setItem(keyOf(kind), id);
  } catch {
    // Without storage only a reload in the middle of the run forgets it.
  }
  return id;
}

/** The run with this id is over; one started since, in another window, stays. */
export function endOwnRun(kind: OwnRunKind, id: string | null): void {
  if (!id || ownRunId(kind) !== id) return;
  try {
    window.localStorage.removeItem(keyOf(kind));
  } catch {
    // As above.
  }
}

const listeners: Record<OwnRunKind, Set<() => void>> = { image: new Set(), video: new Set() };

/** Told when a run this page only watched is over: what it made can be read now. Answers how to stop listening. */
export function onWatchedRunEnd(kind: OwnRunKind, listener: () => void): () => void {
  listeners[kind].add(listener);
  return () => {
    listeners[kind].delete(listener);
  };
}

export function watchedRunEnded(kind: OwnRunKind): void {
  for (const listener of listeners[kind]) listener();
}
