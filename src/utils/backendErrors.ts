/**
 * What the backend refused or could not do, in the app's language. Such an answer has its sentence as a key beside the
 * English one (`say`, as in `memoryRefusal`); every screen reads it through `readErrorDetail`.
 */
import i18next from "i18next";

/** Null for an error without a key this app knows: its own sentence is shown then. */
export function backendErrorText(say: unknown): string | null {
  if (!say || typeof say !== "object") return null;
  const { key, name } = say as { key?: unknown; name?: unknown };
  switch (key) {
    case "diskFull":
      return i18next.t("errors:backend.diskFull", { defaultValue: "The disk is full, so this could not be saved. Free some space on it, then try again." });
    case "unexpected":
      return i18next.t("errors:backend.unexpected", { defaultValue: "Something went wrong in the app. Try again. If it happens again, Settings > Diagnostics has the log with the reason." });
    case "modelDirectory.relative":
      return i18next.t("errors:backend.folderRelative", { defaultValue: "Enter the full path of the folder, or start it with ~." });
    case "modelDirectory.file":
      return i18next.t("errors:backend.folderFile", { defaultValue: "This is a file, not a folder. Choose the folder the file is in." });
    case "modelDirectory.listed":
      return i18next.t("errors:backend.folderListed", { name: String(name ?? ""), defaultValue: "This folder is in the list already, as {name}." });
    case "modelDirectory.gone":
      return i18next.t("errors:backend.folderGone", { defaultValue: "This folder is no longer in the list. Another window may have removed it." });
    default:
      return null;
  }
}
