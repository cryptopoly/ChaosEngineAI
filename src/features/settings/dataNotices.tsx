/**
 * What the user should know about their own files (BC-05, BC-10): one that could not be read, a data folder or a model
 * folder that is not there, old model copies a stopped move left, a very long chat list. Settings > Storage lists all of them; ``DataNoticesDialog`` shows the ones that
 * hide data when the app opens.
 */

import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getStorageNotices, type DataNotice, type StorageNotices } from "../../api/admin";

/** Read once each time the backend is there, and again on ``refresh``. */
export function useStorageNotices(ready: boolean) {
  const [state, setState] = useState<StorageNotices | null>(null);
  const refresh = useCallback(async () => {
    try {
      setState(await getStorageNotices());
    } catch {
      // The Storage page says itself when the backend does not answer.
    }
  }, []);
  useEffect(() => {
    if (ready) void refresh();
  }, [ready, refresh]);
  return { state, refresh };
}

export function DataNoticeText({ notice }: { notice: DataNotice }) {
  const { t } = useTranslation("common");
  const file = (name: string) => {
    switch (name) {
      case "chat-sessions.json":
        return t("dataNotices.file.chats", { defaultValue: "The file with your chats" });
      case "settings.json":
      case "secrets.json":
        return t("dataNotices.file.settings", { defaultValue: "The file with your settings" });
      case "workspaces.json":
        return t("dataNotices.file.workspaces", { defaultValue: "The file with your workspaces" });
      case "benchmark-history.json":
        return t("dataNotices.file.benchmarks", { defaultValue: "The file with your benchmark results" });
      default:
        return name;
    }
  };
  switch (notice.kind) {
    case "unreadable":
      return (
        <>
          <p>{t("dataNotices.unreadable", { file: file(notice.file), defaultValue: "{file} is damaged and could not be read, so the app started a new one. Yours was not deleted. It is kept here:" })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "busy":
      return (
        <>
          <p>{t("dataNotices.busy", { file: file(notice.file), defaultValue: "{file} is in use by another program or cannot be opened, so what is in it is not shown. Nothing was written over it. Close that program (a sync or backup tool, for example): what is in the file comes back with your next change, or when you restart the app. Until then, what you change is not saved." })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "missingFolder":
      return (
        <>
          <p>{t("dataNotices.missingFolder", { defaultValue: "Your data folder is not there or is empty, so the app opened the default folder instead. If it is on a drive or in a synced folder, connect the drive or let the sync finish, then restart the app: your chats and settings are back then. What you write until then stays in the default folder." })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "missingModelFolder":
      return (
        <>
          <p>{t("modelFolder.missing", { defaultValue: "Your model folder cannot be opened or is empty, so its models are not shown. If it is on a drive, connect the drive and restart the app: you do not have to download the models again. If the folder is gone, choose another one in Settings, under Storage." })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "unfinishedMove":
      return (
        <>
          <p>{t("dataNotices.unfinishedMove", { defaultValue: "The data folder was changed, but what you wrote between the change and the restart could not be brought over. It is still in the old folder:" })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "oldModels":
      return (
        <>
          <p>{t("dataNotices.oldModels", { defaultValue: "Your models were moved, but the app was closed while it deleted the old copies. The app no longer uses what is left of them. It is still in this folder:" })}</p>
          <p className="mono-text">{notice.path}</p>
        </>
      );
    case "manyChats":
      return (
        <p>{t("dataNotices.manyChats", { count: notice.count, defaultValue: "You have {count, number} chats. With more than about 1,000 the app gets slower. No chat is ever removed for you: delete the ones you no longer need to make it faster." })}</p>
      );
  }
}
