/**
 * Settings save at once (SHELL-5, D0291): each change is written as it is made, and a short "Saved" note
 * shows beside it. A refused save keeps its reason beside the change until the next save of it goes through.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

export type SaveState =
  | { status: "saving" }
  | { status: "saved" }
  | { status: "error"; message: string; field?: string };

/** How long "Saved" stays on screen. */
export const SAVED_NOTE_MS = 2500;

export function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** One save state per key (a field, a row or a card). ``run`` saves and records how it went; it never throws. */
export function useSaveNotes() {
  const [notes, setNotes] = useState<Record<string, SaveState>>({});
  const timers = useRef<Record<string, number>>({});
  useEffect(() => () => Object.values(timers.current).forEach((id) => window.clearTimeout(id)), []);

  const clear = useCallback((key: string) => {
    window.clearTimeout(timers.current[key]);
    setNotes(({ [key]: _gone, ...rest }) => rest);
  }, []);

  const run = useCallback(async (key: string, save: () => Promise<unknown>, field?: string): Promise<boolean> => {
    window.clearTimeout(timers.current[key]);
    setNotes((current) => ({ ...current, [key]: { status: "saving" } }));
    try {
      await save();
    } catch (err) {
      setNotes((current) => ({ ...current, [key]: { status: "error", message: errorMessage(err), field } }));
      return false;
    }
    setNotes((current) => ({ ...current, [key]: { status: "saved" } }));
    timers.current[key] = window.setTimeout(() => {
      setNotes((current) => (current[key]?.status === "saved" ? (({ [key]: _gone, ...rest }) => rest)(current) : current));
    }, SAVED_NOTE_MS);
    return true;
  }, []);

  return { notes, run, clear };
}

/** "Saving..." / "Saved" / the refusal, for one key; nothing when there is nothing to say. */
export function SaveNote({ state, testId }: { state?: SaveState; testId?: string }) {
  const { t } = useTranslation("common");
  if (!state) return null;
  if (state.status === "error") {
    return (
      <p className="error-text settings-save-note settings-save-note--error" role="alert" data-testid={testId}>
        {state.message}
      </p>
    );
  }
  return (
    <span className="settings-save-note" role="status" aria-live="polite" data-testid={testId}>
      {state.status === "saving"
        ? t("settingsTab.saveNote.saving", { defaultValue: "Saving..." })
        : t("settingsTab.saveNote.saved", { defaultValue: "Saved" })}
    </span>
  );
}

/** Whether ``field`` is the one a refused save named (it stays marked until a save goes through). */
export function fieldInvalid(state: SaveState | undefined, field: string): boolean {
  return state?.status === "error" && state.field === field;
}
