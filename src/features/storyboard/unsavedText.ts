/**
 * Typed text whose save did not land (S-O, defect 14 of S-N). A field that saves on blur hands its text here; when
 * the save is refused (another window changed the project first, or the backend did not answer) the text is kept
 * per field, so the field can show the latest and still offer the user's own words back. The store lives with the
 * open project (`useStoryboard`), so a field that unmounts (the tab hides while the backend is away) finds its text
 * again when it comes back; a copy in this browser's storage does the same after a reload. Nothing typed is replaced
 * without a way back.
 */
import { createContext } from "react";
import { keptUnsaved } from "./keptText";

export type UnsavedKind = "conflict" | "failed";

export interface UnsavedEntry {
  text: string;
  /** Besides why a save did not land: on its way; the page closed before it was saved; the text changed since. */
  kind: UnsavedKind | "sending" | "left" | "changed";
  /** The project's text it was typed over. */
  base?: string;
  /** What the backend said when it refused it. */
  reason?: string;
}

export interface UnsavedTextStore {
  get: (key: string) => UnsavedEntry | null;
  set: (key: string, entry: UnsavedEntry | null) => void;
  subscribe: (listener: () => void) => () => void;
  /** Why the last change of the project failed; set by `useStoryboard` before it resolves the change with false. */
  lastFailure: UnsavedKind | null;
  /** What the backend said about it; null when it did not answer. */
  lastReason: string | null;
}

export function createUnsavedTextStore(projectId?: string | null): UnsavedTextStore {
  const entries = new Map<string, UnsavedEntry>();
  for (const [key, { text, base }] of Object.entries(projectId ? keptUnsaved.read(projectId) : {})) entries.set(key, { text, base, kind: "left" });
  const listeners = new Set<() => void>();
  const store: UnsavedTextStore = {
    get: (key) => entries.get(key) ?? null,
    set: (key, entry) => {
      const before = entries.get(key) ?? null;
      if (!entry && !before) return;
      if (entry && before && entry.text === before.text && entry.kind === before.kind) return;
      if (entry) entries.set(key, entry);
      else entries.delete(key);
      if (projectId) {
        const kept = keptUnsaved.read(projectId);
        if (entry) kept[key] = entry;
        else delete kept[key];
        keptUnsaved.write(projectId, kept);
      }
      for (const listener of Array.from(listeners)) listener();
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    lastFailure: null,
    lastReason: null,
  };
  return store;
}

/** The open project's store; a field outside a project shell (tests, a lone panel) keeps its own. */
export const UnsavedTextContext = createContext<UnsavedTextStore | null>(null);

/** A save a field started: a promise of whether it landed, or nothing (the caller did not say). */
export type SaveResult = Promise<boolean> | void | undefined;

/** The same words in the same lines: a field may tidy the spaces as it saves, and a line may end in \r\n. */
export const sameWords = (a: string, b: string) => tidy(a) === tidy(b);
const tidy = (text: string) => text.replace(/[^\S\n]*\n[^\S\n]*/g, "\n").replace(/[^\S\n]+/g, " ").trim();

/**
 * Follows one save of `text` for `key`, typed over `base`: keeps the text while it is on its way (a reload may come
 * first) and, with the reason, when it does not land. A caller that does not hand back a promise is taken as saved.
 */
export function trackSave(store: UnsavedTextStore, key: string, text: string, result: SaveResult, base?: string): void {
  if (!result || typeof result.then !== "function") {
    store.set(key, null);
    return;
  }
  store.set(key, { text, kind: "sending", base });
  const done = (entry: UnsavedEntry | null) => {
    if (store.get(key)?.text === text) store.set(key, entry); // else newer words took its place
  };
  result.then(
    (ok) => done(ok ? null : { text, kind: store.lastFailure ?? "failed", base, reason: store.lastReason ?? undefined }),
    () => done({ text, kind: "failed", base }),
  );
}
