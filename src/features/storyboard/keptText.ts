/**
 * Typed text a project does not hold yet, in this browser's storage: per project one record per field. A reload or a
 * closed window finds it there (`typedWords.ts`, `unsavedText.ts`). Without storage nothing is kept and nothing fails.
 */
type Kept<T> = Record<string, Record<string, T>>;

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

/** `text` on its way, typed `over` the project's text or over earlier words; `old`: typed over a text that has changed since. */
export const keptWords = keptIn<{ text?: string; over?: string[]; old?: string }>("chaosengine.studio.typedWords");
export const keptUnsaved = keptIn<{ text: string; kind: string; base?: string }>("chaosengine.studio.unsavedText");

/** The project is deleted. */
export function forgetKept(projectId: string): void {
  keptWords.write(projectId, {});
  keptUnsaved.write(projectId, {});
}
