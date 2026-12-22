import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { getStorageNotices, type DataNotice } from "../api/admin";
import { DataNoticeText } from "../features/settings/dataNotices";
import { useDialogFocus } from "../hooks/useDialogFocus";

const DISMISSED_KEY = "chaosengine.dataNotices.dismissed";
const RETRY_MS = 2000;
const RETRY_MAX_MS = 60_000;

function dismissedIds(): string[] {
  try {
    const saved: unknown = JSON.parse(window.localStorage.getItem(DISMISSED_KEY) ?? "[]");
    return Array.isArray(saved) ? saved.map(String) : [];
  } catch {
    return [];
  }
}

const saidOnce = (notice: DataNotice) => notice.kind === "unreadable" || notice.kind === "oldModels";

/** The notices the user has to see at once: their data is not shown. A kept damaged file and old model copies are said once. */
export function noticesToShow(notices: DataNotice[], dismissed: string[]): DataNotice[] {
  return notices.filter((notice) => notice.kind !== "manyChats" && !(saidOnce(notice) && dismissed.includes(notice.id)));
}

/** Asks the backend once, when it first answers, and says what happened to the user's files (BC-05). */
export function DataNoticesDialog() {
  const { t } = useTranslation("common");
  const [notices, setNotices] = useState<DataNotice[]>([]);
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();

  useEffect(() => {
    let timer = 0;
    let gone = false;
    let wait = RETRY_MS;
    const ask = async () => {
      try {
        const { notices: found } = await getStorageNotices();
        if (!gone) setNotices(noticesToShow(found, dismissedIds()));
      } catch {
        if (gone) return;
        timer = window.setTimeout(() => void ask(), wait);  // the backend is still starting
        wait = Math.min(wait * 2, RETRY_MAX_MS);
      }
    };
    void ask();
    return () => {
      gone = true;
      window.clearTimeout(timer);
    };
  }, []);

  const close = () => {
    try {
      const seen = notices.filter(saidOnce).map((notice) => notice.id);
      window.localStorage.setItem(DISMISSED_KEY, JSON.stringify([...new Set([...dismissedIds(), ...seen])]));
    } catch {
      // Without storage it is said again at the next start.
    }
    setNotices([]);
  };
  useDialogFocus(dialogRef, { active: notices.length > 0, onEscape: close });
  if (notices.length === 0) return null;
  return (
    <div className="modal-overlay">
      <div ref={dialogRef} className="modal-content" role="alertdialog" aria-modal="true" aria-labelledby={titleId} data-testid="data-notices">
        <div className="modal-header">
          <h3 id={titleId}>
            {notices.every((notice) => notice.kind === "oldModels")
              ? t("dataNotices.titleOldModels", { defaultValue: "Old copies of your models are left" })
              : t("dataNotices.title", { defaultValue: "Some of your data is not shown" })}
          </h3>
        </div>
        <div className="modal-body">
          <div className="control-stack">
            {notices.map((notice) => <DataNoticeText key={notice.id} notice={notice} />)}
            <p className="help-text">{t("dataNotices.findAgain", { defaultValue: "You can read this again in Settings, under Storage." })}</p>
          </div>
        </div>
        <div className="modal-footer">
          <button className="primary-button" type="button" onClick={close}>{t("dataNotices.understood", { defaultValue: "OK" })}</button>
        </div>
      </div>
    </div>
  );
}
