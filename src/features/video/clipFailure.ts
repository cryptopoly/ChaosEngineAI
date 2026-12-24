/**
 * What the run dialog says of a clip that was refused or failed: a sentence first, and what the engine wrote behind
 * Technical details (VID-12); and whether a yes to this one run lifts the refusal (VID-09, D0308).
 */
import i18next from "i18next";
import { plainRunFailure } from "../../utils/runFailure";

export interface ClipFailure {
  text: string;
  /** What the engine wrote. */
  raw: string | null;
  /** Only the estimate of the memory it needs stopped it: "Run anyway" may be offered. */
  canRunAnyway: boolean;
  /** Nothing says why, so other settings are worth a try. */
  hint: boolean;
}

/** How the backend starts the message of a run that broke off, before the engine's own words. */
const BROKE_OFF = /^(?:Video generation|Lip sync) failed for [^\n]+?: /i;
/** Longer than this, or on several lines, and it is an engine's log rather than a sentence. */
const SENTENCE_CHARS = 240;

export function readClipFailure(error: unknown, ranAnyway: boolean): ClipFailure {
  const message = error instanceof Error ? error.message : i18next.t("studio:runErrors.video", { defaultValue: "Video generation failed." });
  // A refusal for lack of memory comes with its key (`ClipError`); every key has its own sentence.
  const key = (error as { key?: unknown } | null)?.key;
  const failure = (text: string, raw: string | null, hint: boolean): ClipFailure => ({
    text, raw, hint, canRunAnyway: key === "modelFree" && !ranAnyway,
  });
  if (BROKE_OFF.test(message)) {
    const plain = plainRunFailure(message);
    if (plain.length <= SENTENCE_CHARS && !plain.includes("\n")) return failure(plain, null, true);
    return failure(i18next.t("studio:clipsPage.brokeOff", { defaultValue: "The engine stopped with an error before the clip was finished." }), message, true);
  }
  // `clip_failure.with_advice`: the sentence with its advice, a blank line, then the engine's words.
  const cut = message.indexOf("\n\n");
  if (cut > 0) return failure(message.slice(0, cut), message.slice(cut).trim(), false);
  return failure(plainRunFailure(message), null, false);
}
