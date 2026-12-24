/**
 * The picture and clip runs this browser started. Every run has an id of the page's own, sent with the request and with
 * Cancel, so Cancel stops that run and no other. It is kept until the run ends: a page that is loaded again in the middle
 * of a run still knows that the run is the person's own. There can be several: another window's, or one started after a
 * reload while the first goes on.
 */
export type OwnRunKind = "image" | "video";

const keyOf = (kind: OwnRunKind) => `chaosengine.${kind}Run.v1`;

/** Of runs whose end this browser never saw (its window was closed) no more than this many ids stay. */
const KEPT = 5;

/** The runs started here that have not ended as far as this browser knows, the latest last. */
export function ownRunIds(kind: OwnRunKind): string[] {
  try {
    const kept: unknown = JSON.parse(window.localStorage.getItem(keyOf(kind)) ?? "[]");
    return Array.isArray(kept) ? kept.filter((id) => typeof id === "string") : [];
  } catch {
    return [];
  }
}

function keep(kind: OwnRunKind, ids: string[]): void {
  try {
    if (ids.length > 0) window.localStorage.setItem(keyOf(kind), JSON.stringify(ids));
    else window.localStorage.removeItem(keyOf(kind));
  } catch {
    // Without storage only a reload in the middle of a run forgets it.
  }
}

/** A new run's id, kept from now on. Not ``crypto.randomUUID``, which a page opened over plain http lacks. */
export function beginOwnRun(kind: OwnRunKind): string {
  const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16).padStart(8, "0")).join("");
  keep(kind, [...ownRunIds(kind), id].slice(-KEPT));
  return id;
}

/** The run with this id is over; the others, started in another window or since, stay. */
export function endOwnRun(kind: OwnRunKind, id: string | null): void {
  const ids = ownRunIds(kind);
  if (id && ids.includes(id)) keep(kind, ids.filter((other) => other !== id));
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
