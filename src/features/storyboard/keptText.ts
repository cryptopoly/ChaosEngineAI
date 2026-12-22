/**
 * Typed text a project does not hold yet, in this browser's storage: per project one record per field, in
 * `typedWords.ts` also per window. A reload or a closed window finds it there (`typedWords.ts`, `unsavedText.ts`).
 * Without storage nothing is kept and nothing fails.
 */
type Kept<T> = Record<string, Record<string, T>>;

/** Words on their way to the project (`typedWords.ts`). */
export interface Words {
  text: string;
  /** What they were typed over: the project's text then, or the person's words before them. */
  over: string;
  /** Sent even when newer words follow, so Undo has them. */
  pinned?: boolean;
  /** Left by a page that is gone: saved only over the text they were typed over. */
  left?: boolean;
  /** Given up while on their way: not sent again, and this, the project's own text, is put back if they land. */
  given?: string;
  /** Not the person's words but the text put back over those. */
  back?: boolean;
}

function keptIn<T>(storageKey: string) {
  const all = (): Kept<T> => {
    try {
      return (JSON.parse(localStorage.getItem(storageKey) ?? "{}") as Kept<T>) ?? {};
    } catch {
      return {};
    }
  };
  return {
    read: (projectId: string): Record<string, T> => all()[projectId] ?? {},
    /** The project's records; none takes the project out. */
    write(projectId: string, records: Record<string, T>): void {
      const kept = all();
      if (Object.keys(records).length > 0) kept[projectId] = records;
      else delete kept[projectId];
      try {
        if (Object.keys(kept).length > 0) localStorage.setItem(storageKey, JSON.stringify(kept));
        else localStorage.removeItem(storageKey);
      } catch {
        // Full or switched off: the text is still on the page.
      }
    },
  };
}

/** One window's words for one field: `out` on their way, the oldest first; `old` typed over a text that has changed since. */
export const keptWords = keptIn<{ out?: Words[]; old?: string[] }>("chaosengine.studio.typedWords");
export const keptUnsaved = keptIn<{ text: string; kind: string; base?: string }>("chaosengine.studio.unsavedText");

/** The project is deleted. */
export function forgetKept(projectId: string): void {
  keptWords.write(projectId, {});
  keptUnsaved.write(projectId, {});
}
