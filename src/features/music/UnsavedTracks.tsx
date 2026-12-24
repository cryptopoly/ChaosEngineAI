/**
 * Finished tracks and sounds the Music Library could not take (a full disk, a folder the app may not write to). The
 * backend keeps their audio; here they say why, and can be saved again or deleted. Shown in the Studio and the Library.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { UseMusicState } from "../../hooks/useMusicState";
import type { MusicLibraryItem, MusicUnsavedItem } from "../../types";
import { ConfirmDialog } from "../storyboard/ConfirmDialog";

export interface UnsavedTracksProps {
  library: Pick<UseMusicState["library"], "unsaved" | "saveUnsaved" | "deleteUnsaved">;
  /** Only the Studio's own kind; the Library shows both. */
  kind?: MusicLibraryItem["kind"];
  /** The track is in the Library now. */
  onSaved?: (item: MusicLibraryItem) => void;
}

export function UnsavedTracks({ library, kind, onSaved }: UnsavedTracksProps) {
  const { t } = useTranslation("studio");
  const [busy, setBusy] = useState<string | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const items = library.unsaved.filter((item) => !kind || item.kind === kind);

  // After a try or a delete the button that was pressed was off or is gone, which drops the focus to the top of the page:
  // it goes back to Save again, or stays here, before what was saved. A person who went elsewhere stays there.
  const [over, setOver] = useState<{ id: string; saved?: MusicLibraryItem } | null>(null);
  const here = useRef<HTMLParagraphElement>(null);
  const again = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const active = document.activeElement;
    if (over && (!active || active === document.body || active.matches(":disabled"))) (again.current ?? here.current)?.focus({ preventScroll: true });
  }, [over]);

  function reason(item: MusicUnsavedItem): string {
    if (item.saveError.code === "disk-full") return t("musicPages.unsaved.diskFull", { defaultValue: "The disk is full. Free some space, then save it again." });
    if (item.saveError.code === "not-writable") return t("musicPages.unsaved.notWritable", { defaultValue: "The app cannot write to the library's folder." });
    return item.saveError.text;
  }

  async function saveAgain(id: string) {
    setBusy(id);
    setFailed(null);
    const saved = await library.saveUnsaved(id);
    setBusy(null);
    setOver({ id, saved: saved ?? undefined });
    if (saved) onSaved?.(saved);
    else setFailed(id);
  }

  async function remove(id: string) {
    setPendingDelete(null);
    await library.deleteUnsaved(id);
    setOver({ id });
  }

  return (
    <>
      {items.length > 0 || over ? (
        <p ref={here} className="sr-only" role="status" tabIndex={-1}>
          {!over?.saved
            ? ""
            : over.saved.kind === "sound"
              ? t("musicPages.soundReady", { defaultValue: "Sound ready" })
              : t("musicPages.trackReady", { defaultValue: "Track ready" })}
        </p>
      ) : null}
      {items.map((item) => (
        <div key={item.id} className="callout warning music-unsaved" role="alert">
          <strong>{t("musicPages.unsaved.title", { defaultValue: "{title} is finished but could not be saved.", title: item.title })}</strong>
          <p>
            {failed === item.id ? `${t("musicPages.unsaved.still", { defaultValue: "Still not saved." })} ` : null}
            {reason(item)} {t("musicPages.unsaved.kept", { defaultValue: "It is kept until you save or delete it." })}
          </p>
          <div className="button-row">
            <button ref={item.id === over?.id ? again : undefined} type="button" className="secondary-button" disabled={busy !== null} onClick={() => void saveAgain(item.id)}>
              {t("musicPages.unsaved.again", { defaultValue: "Save again" })}
            </button>
            <button type="button" className="secondary-button" disabled={busy !== null} onClick={() => setPendingDelete(item.id)}>
              {t("musicLibrary.delete", { defaultValue: "Delete" })}
            </button>
          </div>
        </div>
      ))}
      {pendingDelete ? (
        <ConfirmDialog
          title={t("musicLibrary.delete", { defaultValue: "Delete" })}
          body={<p>{t("musicLibrary.confirmDelete", { defaultValue: "Delete this item and its audio? This cannot be undone." })}</p>}
          confirmLabel={t("musicLibrary.delete", { defaultValue: "Delete" })}
          danger
          onConfirm={() => void remove(pendingDelete)}
          onCancel={() => setPendingDelete(null)}
        />
      ) : null}
    </>
  );
}
