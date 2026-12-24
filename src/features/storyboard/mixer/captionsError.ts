/** What the Captions panel says when the words could not be read from the voice (SF-04): the voice runtime's own sentence. */
import type { TFunction } from "i18next";
import { StoryboardApiError } from "../../../api/storyboard";
import type { VoiceErrorCode } from "../../../types";
import { voiceErrorSentence } from "../../voice/voiceErrorText";

export function captionsErrorText(t: TFunction<"studio">, err: unknown): string {
  const message = err instanceof Error ? err.message : String(err);
  if (!(err instanceof StoryboardApiError) || err.status !== 503 || !err.code || err.code === "unknown") return message;
  if (err.code === "runtime_missing") {
    return t("filmSteps.captions.noRuntime", {
      defaultValue: "Captions from the voice need the voice runtime, which is not installed. Install it under Voice > Models, then press Make from voice again.",
    });
  }
  return voiceErrorSentence(err.code as VoiceErrorCode);
}
