/** "Scan again" above the chat models (SC-9): the scan runs in the background and the list stays as it is meanwhile.
 * Says what the scan changed, and names a model folder that cannot be opened now with how many models it held. */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { LibraryItem, ModelDirectorySetting } from "../../types";

export interface LibraryScanProps {
  library: LibraryItem[];
  /** ``workspace.libraryStatus``; the workspace is read again every two seconds while it is "scanning". */
  status?: "scanning" | "ready";
  folders: Array<ModelDirectorySetting & { awayModelCount?: number }>;
  /** Starts the scan and reads the workspace once. */
  onRescan: () => Promise<unknown>;
}

const pathsOf = (library: LibraryItem[]) =>
  new Set(library.map((item) => item.path).filter((path) => !path.startsWith("download://")));

/** What a scan changed: files that were not listed before, and listed ones it did not find any more. */
export function scanChanges(before: ReadonlySet<string>, library: LibraryItem[]) {
  const now = pathsOf(library);
  return {
    total: now.size,
    added: [...now].filter((path) => !before.has(path)).length,
    gone: [...before].filter((path) => !now.has(path)).length,
  };
}

export function LibraryScan({ library, status, folders, onRescan }: LibraryScanProps) {
  const { t } = useTranslation("library");
  const [asking, setAsking] = useState(false);
  const [before, setBefore] = useState<ReadonlySet<string> | null>(null);
  const [changes, setChanges] = useState<ReturnType<typeof scanChanges> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const scanning = asking || status === "scanning";

  useEffect(() => {
    if (!before || scanning) return;
    setChanges(scanChanges(before, library));
    setBefore(null);
  }, [before, scanning, library]);

  async function rescan() {
    setAsking(true);
    setChanges(null);
    setError(null);
    setBefore(pathsOf(library));
    try {
      await onRescan();
    } catch (err) {
      setBefore(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAsking(false);
    }
  }

  return (
    <>
      <div className="button-row">
        <button className="secondary-button" type="button" disabled={scanning} onClick={() => void rescan()}>
          {scanning
            ? t("models.chat.scan.running", { defaultValue: "Scanning..." })
            : t("models.chat.scan.again", { defaultValue: "Scan again" })}
        </button>
        <span className="muted-text" role="status">
          {changes
            ? t("models.chat.scan.done", {
                defaultValue: "Scan finished: {total, plural, one {# chat model} other {# chat models}} on disk, {added} new, {gone} no longer there.",
                ...changes,
              })
            : null}
        </span>
      </div>
      {error ? (
        <div className="callout error" role="alert">
          <p>{error}</p>
        </div>
      ) : null}
      {folders.filter((folder) => folder.enabled && folder.awayModelCount).map((folder) => (
        <div className="callout warning" role="status" key={folder.id}>
          <p>
            {t("models.chat.scan.away", {
              defaultValue:
                "{folder} cannot be opened now, so the {count, plural, one {# model} other {# models}} found there before {count, plural, one {is} other {are}} not listed. Connect the drive again, or change the folder in Settings.",
              folder: folder.path,
              count: folder.awayModelCount,
            })}
          </p>
        </div>
      ))}
    </>
  );
}
