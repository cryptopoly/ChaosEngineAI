/**
 * A sentence the backend wrote, in the app's language. The answer has the English sentence and beside it a `say`: the
 * key of the sentence in our catalogue and the values in it (`backend_service/helpers/said.py`).
 */
import i18next from "i18next";

export interface Say {
  key: string;
  [value: string]: unknown;
}

/** Null when there is no `say`, or it (or a sentence inside it) has a key we do not know: a newer backend. */
function worded(prefix: string, say: unknown): string | null {
  if (!say || typeof say !== "object") return null;
  const { key, ...given } = say as Say;
  if (typeof key !== "string" || !i18next.exists(prefix + key)) return null;
  const values: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(given)) {
    if (value && typeof value === "object") {
      const inner = worded(prefix, value);
      if (inner === null) return null;
      values[name] = inner;
    } else {
      // "46,1" in German; whole numbers stay numbers, for the plural forms.
      values[name] = typeof value === "number" && !Number.isInteger(value) ? new Intl.NumberFormat(i18next.language).format(value) : value;
    }
  }
  return i18next.t(prefix + key, values);
}

/** The line of a running picture, clip or track (`backend_service/helpers/run_messages.py`). */
export function runMessage(progress: { message: string; say?: Say | null }): string {
  return saidText("common:runPhase.", progress.say, progress.message);
}

/** `prefix` is the group of the texts, with its dot: "library:fitText.". Several `say`s are said one after the other. */
export function saidText(prefix: string, say: unknown, english: string): string {
  const parts = (Array.isArray(say) ? say : [say]).map((one) => worded(prefix, one));
  return parts.length === 0 || parts.includes(null) ? english : parts.join(/^(ja|zh)/.test(i18next.language) ? "" : " ");
}
