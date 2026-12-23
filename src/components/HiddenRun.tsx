/**
 * A picture or clip run whose dialog was put away (M9). The dialog goes on living where it is mounted and draws the
 * same progress, failure and buttons into the place the screen has for them (`HiddenRunPlace`), until it is opened
 * again. Hidden is not cancelled: the run itself, and who may start another one, stay as they are.
 */
import { useEffect, useLayoutEffect, useRef, useSyncExternalStore, type ReactNode, type RefObject } from "react";
import { createPortal } from "react-dom";
import { focusInDialogAbove } from "../hooks/useDialogFocus";

export type RunKind = "image" | "video";

interface RunPlace {
  hidden: boolean;
  /** Where the screen in front shows a hidden run; null on a screen without such a place. */
  place: HTMLElement | null;
  /** The last run ended well while it was hidden: a screen reader is told, on whatever screen the person is. */
  ready: boolean;
}

// One per kind for the whole app: the dialog and the screen that shows its run are far apart in the tree.
const NONE: RunPlace = { hidden: false, place: null, ready: false };
let runs: Record<RunKind, RunPlace> = { image: NONE, video: NONE };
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

/** The words for a run that ended well while hidden. Always there: text in a new live region may not be read out. */
export function HiddenRunReady({ kind, children }: { kind: RunKind; children: ReactNode }) {
  return <p className="sr-only" aria-live="polite">{useRun(kind).ready ? children : null}</p>;
}

/** The result area (or the gallery) around a hidden run: where the focus goes when the button it was on goes. */
const areaAround = (card: HTMLElement | null) => card?.closest<HTMLElement>(".studio-result, .gallery-page") ?? null;

function focusArea(area: HTMLElement | null) {
  if (!area) return;
  area.tabIndex = -1;
  area.focus({ preventScroll: true });
}

export interface HideableRun {
  hidden: boolean;
  hide: () => void;
  open: () => void;
  /** The dialog's content, drawn into the screen's place. */
  render: (content: ReactNode) => ReactNode;
}

/**
 * For the dialog of a run. ``ended``: it failed or was cancelled, which stays in the screen's place until it is closed. A
 * run that ends well while hidden closes its dialog: the screen shows the result by itself. ``result``: it brought one.
 */
export function useHideableRun(
  kind: RunKind,
  { show, busy, startedAt, ended, result, onClose, dialog }: {
    show: boolean; busy: boolean; startedAt: number | null; ended: boolean; result: boolean; onClose: () => void;
    dialog: RefObject<HTMLElement | null>;
  },
): HideableRun {
  const run = useRun(kind);
  const hidden = show && run.hidden;
  const takesFocus = useRef(false);
  // A new run opens its dialog, also when the one before it was hidden.
  useEffect(() => {
    if (startedAt !== null) change(kind, { hidden: false, ready: false });
  }, [kind, startedAt]);
  const over = !show || (hidden && !busy && !ended);
  useEffect(() => {
    if (!over) return;
    if (show) {
      change(kind, { ready: result });
      onClose();
    }
    setRunHidden(kind, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, over]);
  // In the open dialog Hide and Cancel go when the run ends, and the focus with them: it moves on to Done or Close. When
  // Vary seed starts the next run there, it moves to Hide.
  useEffect(() => {
    const box = dialog.current;
    if (!box || box.contains(document.activeElement) || focusInDialogAbove(box, document.activeElement)) return;
    box.querySelector<HTMLElement>(busy ? ".modal-footer button" : ".modal-footer .primary-button")?.focus();
  }, [dialog, busy]);
  return {
    hidden,
    hide: () => {
      takesFocus.current = true;
      setRunHidden(kind, true);
    },
    open: () => {
      focusArea(areaAround(run.place)); // the dialog gives the focus back to it when it closes
      setRunHidden(kind, false);
    },
    render: (content) => run.place && createPortal(<HiddenRunCard takesFocus={takesFocus} ended={ended && !busy}>{content}</HiddenRunCard>, run.place),
  };
}

function HiddenRunCard({ takesFocus, ended, children }: { takesFocus: { current: boolean }; ended: boolean; children: ReactNode }) {
  const card = useRef<HTMLDivElement>(null);
  // Right after Hide the focus goes to the way back; a card that comes with its screen later leaves it alone.
  useEffect(() => {
    if (takesFocus.current) card.current?.querySelector("button")?.focus();
    takesFocus.current = false;
  }, [takesFocus]);
  // Cancel is switched off while it works, and the focus falls out of the page: when the run has ended it goes to Close.
  const focusWasHere = useRef(false);
  useEffect(() => {
    const noted = (event: FocusEvent) => {
      focusWasHere.current = card.current?.contains(event.target as Node) ?? false;
    };
    document.addEventListener("focusin", noted);
    return () => document.removeEventListener("focusin", noted);
  }, []);
  useEffect(() => {
    if (!ended || !focusWasHere.current || document.activeElement !== document.body) return;
    card.current?.querySelector<HTMLElement>(".primary-button")?.focus({ preventScroll: true });
  }, [ended]);
  useLayoutEffect(() => {
    const own = card.current;
    const area = areaAround(own);
    return () => {
      if (!own?.contains(document.activeElement)) return;
      // Once it is gone, not before: a development build runs this with the card still there.
      queueMicrotask(() => {
        if (!own.isConnected) focusArea(area);
      });
    };
  }, []);
  return <div ref={card} className="hidden-run" data-testid="hidden-run">{children}</div>;
}
