/**
 * Typed text whose save did not land (S-O, defect 14 of S-N). A field that saves on blur hands its text here; when
 * the save is refused (another window changed the project first, or the backend did not answer) the text is kept
 * per field, so the field can show the latest and still offer the user's own words back. The store lives with the
 * open project (`useStoryboard`), so a field that unmounts (the tab hides while the backend is away) finds its text
 * again when it comes back; a copy in this browser's storage does the same after a reload. Nothing typed is replaced
 * without a way back.
 */
import { createContext } from "react";

export type UnsavedKind = "conflict" | "failed";

export interface UnsavedEntry {
  text: string;
  kind: UnsavedKind;
}

export interface UnsavedTextStore {
  get: (key: string) => UnsavedEntry | null;
  set: (key: string, entry: UnsavedEntry | null) => void;
  subscribe: (listener: () => void) => () => void;
  /** Why the last change of the project failed; set by `useStoryboard` before it resolves the change with false. */
  lastFailure: UnsavedKind | null;
}

const STORAGE_KEY = "chaosengine.studio.unsavedText";

/** Per project and field; empty when this browser has no storage. */
function readKept(): Record<string, Record<string, UnsavedEntry>> {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}") ?? {};
  } catch {
    return {};
  }
}

export function createUnsavedTextStore(projectId?: string | null): UnsavedTextStore {
  const entries = new Map<string, UnsavedEntry>(Object.entries((projectId && readKept()[projectId]) || {}));
  const keep = () => {
    if (!projectId) return;
    const { [projectId]: _before, ...others } = readKept();
    const kept = entries.size > 0 ? { ...others, [projectId]: Object.fromEntries(entries) } : others;
    try {
      if (Object.keys(kept).length > 0) localStorage.setItem(STORAGE_KEY, JSON.stringify(kept));
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Full or switched off: the text is still here until the page goes.
    }
  };
  const listeners = new Set<() => void>();
  const store: UnsavedTextStore = {
    get: (key) => entries.get(key) ?? null,
    set: (key, entry) => {
      const before = entries.get(key) ?? null;
      if (!entry && !before) return;
      if (entry && before && entry.text === before.text && entry.kind === before.kind) return;
      if (entry) entries.set(key, entry);
      else entries.delete(key);
      keep();
      for (const listener of Array.from(listeners)) listener();
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    lastFailure: null,
  };
  return store;
}

/** The open project's store; a field outside a project shell (tests, a lone panel) keeps its own. */
export const UnsavedTextContext = createContext<UnsavedTextStore | null>(null);

/** A save a field started: a promise of whether it landed, or nothing (the caller did not say). */
export type SaveResult = Promise<boolean> | void | undefined;

/**
 * Follows one save of `text` for `key`: clears the kept text when it lands, keeps it with the reason when it does
 * not. A caller that does not hand back a promise is taken as saved.
 */
export function trackSave(store: UnsavedTextStore, key: string, text: string, result: SaveResult): void {
  if (!result || typeof result.then !== "function") {
    store.set(key, null);
    return;
  }
  result.then(
    (ok) => store.set(key, ok ? null : { text, kind: store.lastFailure ?? "failed" }),
    () => store.set(key, { text, kind: "failed" }),
  );
}
