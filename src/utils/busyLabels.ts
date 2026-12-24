/** What the picture and clip hooks say while they work, in the person's language (IMG-22). */
import i18next from "i18next";

const imageModel = () => i18next.t("studio:picturePages.busy.imageModel", { defaultValue: "the image model" });
const videoModel = () => i18next.t("studio:picturePages.busy.videoModel", { defaultValue: "the video model" });

const nameOf = (kind: "image" | "video", name: string | null | undefined) => name || (kind === "image" ? imageModel() : videoModel());

export function loadingModelLabel(kind: "image" | "video", name?: string | null): string {
  return i18next.t("studio:picturePages.busy.loading", { defaultValue: "Loading {name} into memory…", name: nameOf(kind, name) });
}

export function unloadingModelLabel(kind: "image" | "video", name?: string | null): string {
  return i18next.t("studio:picturePages.busy.unloading", { defaultValue: "Unloading {name} from memory…", name: nameOf(kind, name) });
}

export function gpuStartLabel(): string {
  return i18next.t("studio:picturePages.busy.gpuStart", { defaultValue: "Starting the GPU bundle install…" });
}

/** The install goes on; only the look at it failed. */
export function gpuUnreadLabel(): string {
  return i18next.t("studio:picturePages.busy.gpuUnread", { defaultValue: "The install goes on. Its progress could not be read just now." });
}

export function gpuRestartText(): string {
  return i18next.t("studio:picturePages.busy.gpuRestart", { defaultValue: "Restart the backend to activate GPU acceleration." });
}

/** The family of rows that are tracked but not in the catalogue. */
export function trackedFamilyName(): string {
  return i18next.t("studio:picturePages.tracked", { defaultValue: "Latest / Tracked" });
}
