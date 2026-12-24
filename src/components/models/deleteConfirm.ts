/**
 * Confirmation before a Models page deletes model files.
 *
 * Chat always asked; image and video deleted at once, shared downloads
 * included. Every area now asks, and when several catalog rows share one
 * download the message names the rows that lose their files too.
 */

import i18next from "i18next";
import { appConfirmAction } from "../../utils/appConfirm";
import { number } from "../../utils/format";
import type { ModelEntry } from "./modelEntry";

const MAX_NAMED_SIBLINGS = 6;

export function buildDeleteConfirmMessage(
  entry: Pick<ModelEntry, "name" | "repo" | "localPath" | "deleteTarget" | "shared" | "downloadFile">,
): string {
  const place = entry.localPath || entry.deleteTarget || entry.repo;
  // A model with its own file in a repo with other models loses that file alone.
  const target = entry.downloadFile ? `${place}${place.includes("\\") ? "\\" : "/"}${entry.downloadFile}` : place;
  const lines = [
    i18next.t("library:models.delete.confirmTitle", {
      defaultValue: "Delete the files of \"{name}\"?",
      name: entry.name,
    }),
    i18next.t("library:models.delete.confirmTarget", {
      defaultValue: "This removes {target} from disk. It cannot be undone.",
      target,
    }),
  ];
  const shared = entry.shared;
  if (shared && shared.count > 0) {
    const named = shared.siblingNames.slice(0, MAX_NAMED_SIBLINGS);
    const more = Math.max(0, shared.count - named.length);
    const list = named.length > 0
      ? named.map((name) => `• ${name}`).join("\n")
      : "";
    lines.push(
      i18next.t("library:models.delete.confirmShared", {
        defaultValue:
          "{count, plural, one {# other model uses} other {# other models use}} the same download and will be removed too:",
        count: shared.count,
      }),
    );
    if (list) lines.push(list);
    if (more > 0) {
      lines.push(
        i18next.t("library:models.delete.confirmSharedMore", {
          defaultValue: "and {count} more",
          count: more,
        }),
      );
    }
  }
  return lines.join("\n\n");
}

export type ConfirmFn = (message: string) => boolean | Promise<boolean>;

/** The app's own dialog, with Delete as a destructive button. */
export function confirmDeleteInApp(message: string): Promise<boolean> {
  return appConfirmAction(message, "delete", {
    title: i18next.t("library:models.delete.confirmDialogTitle", { defaultValue: "Delete model files" }),
  });
}

const ASK_ABOVE_GB = 1;

/** The part of a download that is on disk, before it goes: more than 1 GB of it asks like a whole model does (MS-10).
 * Resolves whether it ran. */
export async function confirmAndDeleteDownload(
  name: string,
  downloadedGb: number | null | undefined,
  onDelete: () => void,
  confirm: ConfirmFn = confirmDeleteInApp,
): Promise<boolean> {
  if ((downloadedGb ?? 0) > ASK_ABOVE_GB) {
    const wanted = await confirm(
      i18next.t("library:models.delete.confirmDownload", {
        defaultValue: "Delete the unfinished download of \"{name}\"?\n\n{size} GB of it is on disk. After this, a new download starts from the beginning.",
        name,
        size: number(downloadedGb as number),
      }),
    );
    if (!wanted) return false;
  }
  onDelete();
  return true;
}

/** Ask, then run ``onDelete`` only on a yes. Resolves whether it ran. */
export async function confirmAndDelete(
  entry: Pick<ModelEntry, "name" | "repo" | "localPath" | "deleteTarget" | "shared" | "downloadFile">,
  onDelete: (target: string) => void,
  confirm: ConfirmFn = confirmDeleteInApp,
): Promise<boolean> {
  if (!(await confirm(buildDeleteConfirmMessage(entry)))) return false;
  onDelete(entry.deleteTarget);
  return true;
}
