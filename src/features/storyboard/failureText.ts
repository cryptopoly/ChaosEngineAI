/**
 * Plain-language failures with one action (Storyboard UX audit, change 5). The backend stores a failure code and an
 * action code beside the raw error text (`backend_service/storyboard/failure.py`, `guide.failures`); this turns
 * them into the sentence the card shows and the one button that helps. The raw text stays behind Details.
 *
 * A code a newer backend sends that this list lacks reads as "unknown" with the backend's own sentence.
 */
import type { StoryboardFailure, StoryboardFailureAction } from "../../types";
import type { TFn } from "./qualityText";

type FailureLike = Pick<StoryboardFailure, "code" | "kind" | "engine"> & { message?: string; action?: StoryboardFailureAction | string };

/** The plain sentence for a failure. */
export function failureSentence(t: TFn, failure: FailureLike | null | undefined): string {
  switch (failure?.code) {
    case "out-of-memory":
      return t("board.failure.outOfMemory", { defaultValue: "There was not enough free memory to make this shot at this size." });
    case "model-missing":
      return t("board.failure.modelMissing", { defaultValue: "The model this shot needs is not installed." });
    case "engine-missing":
      return failure.engine
        ? t("engineMissing.notInstalled", { engine: failure.engine, defaultValue: "This model runs on the {engine} engine, which is not installed yet." })
        : t("board.failure.engineMissing", { defaultValue: "The engine this shot's model runs on is not installed." });
    case "model-too-large":
      return t("board.failure.modelTooLarge", { defaultValue: "The downloaded model is probably too large for this computer, so Automatic leaves it out. Choose it under Models on Overview to use it anyway, or get a smaller one." });
    case "needs-nvidia":
      return t("needsNvidia.text", { defaultValue: "This model runs only on an NVIDIA graphics card, and none was found in this computer. Choose another model." });
    case "lipsync-model":
      return t("board.failure.lipsyncModel", { defaultValue: "The video model in this project cannot lip-sync this shot's vocal." });
    case "download-blocked":
      return t("board.failure.downloadBlocked", { defaultValue: "The model could not be downloaded. It may need its licence accepted, or the connection is down." });
    case "video-tools-missing":
      return t("board.failure.videoToolsMissing", { defaultValue: "The video tools are not installed." });
    case "size-over-cap":
      return t("board.failure.sizeOverCap", { defaultValue: "This shot is larger than the model can make." });
    case "references-unsupported":
      return t("board.failure.referencesUnsupported", { defaultValue: "The model cannot take this shot's pictures (a start, end or reference picture)." });
    case "no-prompt":
      return t("board.failure.noPrompt", { defaultValue: "This shot has nothing to make it from. Write its prompt first." });
    case "disk-full":
      return t("board.failure.diskFull", { defaultValue: "The disk is full, so the shot could not be saved. Free some space, then try again." });
    case "cancelled":
      return t("board.failure.cancelled", { defaultValue: "The shot was stopped before it finished." });
    case "unknown":
    case undefined:
      return t("board.failure.unknown", { defaultValue: "The shot did not render." });
    default:
      // A code from a newer backend: its own sentence is better than a guess.
      return (failure as FailureLike).message?.trim() || t("board.failure.unknown", { defaultValue: "The shot did not render." });
  }
}
