/**
 * A picture or clip run whose dialog was put away (M9). The dialog goes on living where it is mounted and draws the
 * same progress, failure and buttons into the place the screen has for them (`HiddenRunPlace`), until it is opened
 * again. Hidden is not cancelled: the run itself, and who may start another one, stay as they are.
 */
import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";
import { createPortal } from "react-dom";

export type RunKind = "image" | "video";

interface RunPlace {
  hidden: boolean;
  /** Where the screen in front shows a hidden run; null on a screen without such a place. */
  place: HTMLElement | null;
}

// One per kind for the whole app: the dialog and the screen that shows its run are far apart in the tree.
let runs: Record<RunKind, RunPlace> = { image: { hidden: false, place: null }, video: { hidden: false, place: null } };
const listeners = new Set<() => void>();

function change(kind: RunKind, next: Partial<RunPlace>) {
  runs = { ...runs, [kind]: { ...runs[kind], ...next } };
  for (const listener of listeners) listener();
}

export function setRunHidden(kind: RunKind, hidden: boolean) {
  if (runs[kind].hidden !== hidden) change(kind, { hidden });
}

/** A run is hidden and the screen in front has no place for it: what must be known now is said elsewhere. */
export const runOutOfSight = (kind: RunKind): boolean => runs[kind].hidden && runs[kind].place === null;

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

const useRun = (kind: RunKind) => useSyncExternalStore(subscribe, () => runs[kind], () => runs[kind]);

/** The place for a hidden run on a screen that starts such runs; nothing while there is none. */
export function HiddenRunPlace({ kind }: { kind: RunKind }) {
  const { hidden } = useRun(kind);
  return hidden ? <div ref={PLACE[kind]} /> : null;
}

// The same function every time, or React would take the place away and give it back at each render.
const PLACE: Record<RunKind, (place: HTMLElement | null) => void> = {
  image: (place) => change("image", { place }),
  video: (place) => change("video", { place }),
};

export interface HideableRun {
  hidden: boolean;
  hide: () => void;
  open: () => void;
  /** The dialog's content, drawn into the screen's place. */
  render: (content: ReactNode) => ReactNode;
}

/**
 * For the dialog of a run. ``ended``: it failed or was cancelled, which stays in the screen's place until it is closed. A
 * run that ends well while hidden closes its dialog: the screen shows the result by itself.
 */
export function useHideableRun(
  kind: RunKind,
  { show, busy, startedAt, ended, onClose }: { show: boolean; busy: boolean; startedAt: number | null; ended: boolean; onClose: () => void },
): HideableRun {
  const run = useRun(kind);
  const hidden = show && run.hidden;
  const takesFocus = useRef(false);
  // A new run opens its dialog, also when the one before it was hidden.
  useEffect(() => {
    if (startedAt !== null) setRunHidden(kind, false);
  }, [kind, startedAt]);
  const over = !show || (hidden && !busy && !ended);
  useEffect(() => {
    if (!over) return;
    if (show) onClose();
    setRunHidden(kind, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, over]);
  return {
    hidden,
    hide: () => {
      takesFocus.current = true;
      setRunHidden(kind, true);
    },
    open: () => setRunHidden(kind, false),
    render: (content) => run.place && createPortal(<HiddenRunCard takesFocus={takesFocus}>{content}</HiddenRunCard>, run.place),
  };
}

function HiddenRunCard({ takesFocus, children }: { takesFocus: { current: boolean }; children: ReactNode }) {
  const card = useRef<HTMLDivElement>(null);
  // Right after Hide the focus goes to the way back; a card that comes with its screen later leaves it alone.
  useEffect(() => {
    if (takesFocus.current) card.current?.querySelector("button")?.focus();
    takesFocus.current = false;
  }, [takesFocus]);
  return <div ref={card} className="hidden-run" data-testid="hidden-run">{children}</div>;
}
