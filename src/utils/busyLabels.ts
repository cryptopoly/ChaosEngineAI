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

/** The busy line's values are compared elsewhere, so they stay as they are and are translated where they are shown. */
const BUSY_LINES: Record<string, () => string> = {
  "Connecting...": () => i18next.t("common:busyLine.connecting", { defaultValue: "Connecting..." }),
  "Idle": () => i18next.t("common:sidebar.engineIdle", { defaultValue: "Idle" }),
  "Loading model...": () => i18next.t("common:busyLine.loadingModel", { defaultValue: "Loading model..." }),
  "Reloading model for updated launch settings...": () => i18next.t("common:busyLine.reloadingSettings", { defaultValue: "Reloading model for updated launch settings..." }),
  "Reloading with Vision on...": () => i18next.t("common:busyLine.reloadingVision", { defaultValue: "Reloading with Vision on..." }),
  "Running benchmark...": () => i18next.t("common:busyLine.benchmark", { defaultValue: "Running benchmark..." }),
  "Converting model...": () => i18next.t("common:busyLine.converting", { defaultValue: "Converting model..." }),
  "Saving settings...": () => i18next.t("common:busyLine.savingSettings", { defaultValue: "Saving settings..." }),
  "Restarting server to apply changes...": () => i18next.t("common:busyLine.restartToApply", { defaultValue: "Restarting server to apply changes..." }),
  "Stopping server...": () => i18next.t("common:busyLine.stopping", { defaultValue: "Stopping server..." }),
  "Restarting server...": () => i18next.t("common:busyLine.restarting", { defaultValue: "Restarting server..." }),
};

/** A value that is not in the list (already translated, or new) is shown as it is. */
export function busyText(value: string): string {
  return BUSY_LINES[value]?.() ?? value;
}

/** The other words of the family of tracked rows. */
export function trackedFamilyTexts(kind: "image" | "video"): { provider: string; headline: string; summary: string; updatedLabel: string } {
  return {
    provider: i18next.t("studio:picturePages.trackedFamily.provider", { defaultValue: "Community" }),
    headline: kind === "image"
      ? i18next.t("studio:picturePages.trackedFamily.imageHeadline", { defaultValue: "Community and tracked image models" })
      : i18next.t("studio:picturePages.trackedFamily.videoHeadline", { defaultValue: "Tracked video models not in the curated catalog" }),
    summary: kind === "image"
      ? i18next.t("studio:picturePages.trackedFamily.imageSummary", { defaultValue: "Additional image models tracked by ChaosEngineAI" })
      : i18next.t("studio:picturePages.trackedFamily.videoSummary", { defaultValue: "Additional video models tracked by ChaosEngineAI" }),
    updatedLabel: i18next.t("studio:picturePages.trackedFamily.updated", { defaultValue: "Tracked" }),
  };
}
