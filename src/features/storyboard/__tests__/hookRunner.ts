/** Mounts one hook without a DOM: enough of React 18's dispatcher for state, refs, callbacks, memos and effects. */
import * as React from "react";

interface Cell { value?: unknown; set?: (next: unknown) => void; deps?: unknown[]; effect?: boolean; next?: (() => unknown) | null; clean?: () => void }

const dispatcher = (React as unknown as {
  __SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED: { ReactCurrentDispatcher: { current: unknown } };
}).__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED.ReactCurrentDispatcher;

const same = (a?: unknown[], b?: unknown[]) => Boolean(a && b && a.length === b.length && a.every((x, i) => Object.is(x, b[i])));

export function mountHook<R>(hook: () => R) {
  const cells: Cell[] = [];
  let at = 0;
  let queued = false;
  let gone = false;
  let result!: R;
  const cell = (make: () => Cell) => (cells[at] ??= make(), cells[at++]);
  const memo = (make: () => unknown, deps: unknown[]) => {
    const c = cell(() => ({}));
    if (!same(c.deps, deps)) Object.assign(c, { value: make(), deps });
    return c.value;
  };
  const hooks = {
    useState(init: unknown) {
      const c = cell(() => {
        const made: Cell = { value: typeof init === "function" ? init() : init };
        made.set = (next) => {
          const value = typeof next === "function" ? next(made.value) : next;
          if (Object.is(value, made.value)) return;
          made.value = value;
          if (queued || gone) return;
          queued = true;
          queueMicrotask(() => { queued = false; if (!gone) render(); });
        };
        return made;
      });
      return [c.value, c.set];
    },
    useRef: (init: unknown) => cell(() => ({ value: { current: init } })).value,
    useCallback: (fn: unknown, deps: unknown[]) => memo(() => fn, deps),
    useMemo: memo,
    useContext: (context: { _currentValue: unknown }) => context._currentValue,
    useSyncExternalStore(subscribe: (changed: () => void) => () => void, read: () => unknown) {
      const [, changed] = hooks.useState(0) as [number, (next: (n: number) => number) => void];
      hooks.useEffect(() => subscribe(() => changed((n) => n + 1)), [subscribe]);
      return read();
    },
    useEffect(fn: () => unknown, deps?: unknown[]) {
      const c = cell(() => ({ effect: true }));
      if (!same(c.deps, deps)) c.next = fn;
      c.deps = deps;
    },
    useLayoutEffect: (fn: () => unknown, deps?: unknown[]) => hooks.useEffect(fn, deps),
  };
  function render() {
    at = 0;
    const before = dispatcher.current;
    dispatcher.current = hooks;
    try { result = hook(); } finally { dispatcher.current = before; }
    const due = cells.filter((c) => c.next);
    due.forEach((c) => c.clean?.());
    for (const c of due) {
      const run = c.next!;
      c.next = null;
      c.clean = run() as (() => void) | undefined;
    }
  }
  render();
  return {
    get now() { return result; },
    /** Render again, as a parent's new props would. */
    rerender() { render(); },
    unmount() { gone = true; cells.forEach((c) => c.effect && c.clean?.()); },
  };
}
