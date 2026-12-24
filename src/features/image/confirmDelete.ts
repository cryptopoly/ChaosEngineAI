import i18next from "i18next";
import { appConfirmAction } from "../../utils/appConfirm";

/** Asks before a saved picture or clip is deleted for good, in the words Voice and Music use. */
export function confirmDeleteOutput(kind: "image" | "clip"): Promise<boolean> {
  return appConfirmAction(
    kind === "image"
      ? i18next.t("studio:picturePages.deleteImage", { defaultValue: "Delete this image and its file? This cannot be undone." })
      : i18next.t("studio:picturePages.deleteClip", { defaultValue: "Delete this clip and its file? This cannot be undone." }),
    "delete",
  );
}
