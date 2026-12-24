import { useEffect, useRef, useState } from "react";

/**
 * Keeps the keyboard with a run (SND-19). What started it goes away or is off while it goes on, which drops the focus to
 * the top of the page: Cancel gets it, and at the end it goes back to where it was, or to the button that makes the next
 * one. A person who went elsewhere stays there, and nothing scrolls. `ready` is for a status region: the run that just
 * ended brought a new result (`newest` is the id of the newest one).
 */
export function useRunFocus(running: boolean, newest: string | undefined) {
  const make = useRef<HTMLButtonElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const run = useRef<{ from: Element | null; before: string | undefined } | null>(null);
  const opened = useRef(false);
  const [ready, setReady] = useState(false);
  const newestNow = useRef(newest);
  newestNow.current = newest;

  useEffect(() => {
    const active = document.activeElement;
    const lost = !active || active === document.body || active.matches(":disabled");
    if (running) {
      // A page that opens on a run that goes on already took no focus from anyone.
      const moves = opened.current && lost;
      run.current = { from: moves ? active : null, before: newestNow.current };
      if (moves) cancel.current?.focus({ preventScroll: true });
      setReady(false);
    } else if (run.current) {
      const { from, before } = run.current;
      run.current = null;
      if (from && lost) (from.matches(":is(button, textarea, input):enabled") && from.isConnected ? (from as HTMLElement) : make.current)?.focus({ preventScroll: true });
      setReady(newestNow.current !== undefined && newestNow.current !== before);
    }
    opened.current = true;
  }, [running]);

  return { make, cancel, ready };
}
