import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { getStorageSettings, updateHfCachePath, updateSharedModelsDir, type StorageSettingsSnapshot } from "../../api";
import { startModelMove, type DataNotice } from "../../api/admin";
import { appConfirmAction } from "../../utils/appConfirm";
import { DataNoticeText } from "./dataNotices";
import { folderExample } from "./folderExample";
import { ModelMoveStatus, isMoveActive, useMoveJobPoll } from "./ModelMoveStatus";
import { formatBytes } from "../../utils/format";
import { SaveNote, useSaveNotes } from "./saveNote";

export interface ModelStoragePanelProps {
  backendOnline: boolean;
  onRestartServer: () => void;
  busyAction: string | null;
  onPickDirectory: (currentPath?: string) => Promise<string | null>;
  /** The computer's system, for the example folders. */
  platform?: string;
  /** The chosen folder cannot be opened. */
  missing?: DataNotice;
}

export function ModelStoragePanel({
  backendOnline,
  onRestartServer,
  busyAction,
  onPickDirectory,
  platform,
  missing,
}: ModelStoragePanelProps) {
  const { t } = useTranslation("common");
  // ``restartRequired``: the backend's own answer, so the restart button is still there when this tab is opened again.
  const [snapshot, setSnapshot] = useState<StorageSettingsSnapshot | null>(null);
  const [draftPath, setDraftPath] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedMessage, setSavedMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [startingMove, setStartingMove] = useState(false);
  const [deleteOld, setDeleteOld] = useState(true);
  const [resetAsked, setResetAsked] = useState(false);
  const [lmDraft, setLmDraft] = useState<string | null>(null);
  const { notes, run } = useSaveNotes();
  const lmSaving = notes.sharedDir?.status === "saving";

  /** The shared models folder saves on leaving the field, Enter or a Browse pick (SHELL-5). */
  function saveSharedDir(value: string | null) {
    if (lmSaving || value === null || value.trim() === (snapshot?.lmstudioDir ?? "").trim()) {
      setLmDraft(null);
      return;
    }
    void run("sharedDir", async () => {
      await updateSharedModelsDir(value.trim());
      setLmDraft(null);
      await refresh();
    });
  }

  const refresh = useCallback(async () => {
    if (!backendOnline) return;
    setLoading(true);
    setError(null);
    try {
      const next = await getStorageSettings();
      setSnapshot(next);
      // Only seed the input on first load or after a save — don't clobber
      // the user's in-progress edit on a background refresh.
      setDraftPath((prev) => (prev === "" ? next.configuredPath : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [backendOnline]);

  // Again after a restart: the folder in use, and a finished move, are then no longer what is on screen.
  const restarting = busyAction === "Restarting server...";
  useEffect(() => {
    if (!backendOnline || restarting) return;
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline, restarting]);

  const moveJob = snapshot?.moveJob;
  const moveActive = moveJob !== undefined && isMoveActive(moveJob);

  // Poll the job state while it's running so the progress bar keeps moving
  // without the user having to click refresh.
  useMoveJobPoll(moveActive, (job) => {
    setSnapshot((prev) => (prev ? { ...prev, moveJob: job } : prev));
    if (job.phase !== "done") return;
    // The finished move saved the new path itself: the field takes it as it was saved.
    setDraftPath("");
    void refresh();
  });

  /** Another path in the field: what was said about the one before, and the question about a reset, are over. */
  function changeDraft(path: string) {
    setDraftPath(path);
    setSavedMessage(null);
    setResetAsked(false);
  }

  async function handleBrowse() {
    const next = await onPickDirectory(draftPath);
    if (next) changeDraft(next);
  }

  /** The cache path is read when the backend starts, so it saves with a restart (SHELL-5). */
  async function handleSaveAndRestart() {
    if (saving) return;
    setSaving(true);
    setError(null);
    setSavedMessage(null);
    try {
      const result = await updateHfCachePath(draftPath.trim());
      setSavedMessage(t("modelStoragePanel.pathSaved", { defaultValue: "Path saved." }));
      await refresh();
      if (result.restartRequired) onRestartServer();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  async function handleReset() {
    if (saving) return;
    setDraftPath("");
    setResetAsked(false);
    setSaving(true);
    setError(null);
    setSavedMessage(null);
    try {
      const result = await updateHfCachePath("");
      setSavedMessage(
        result.restartRequired
          ? t("modelStoragePanel.resetDoneRestart", { defaultValue: "Reset to default. Restart the backend to use the default location." })
          : t("modelStoragePanel.resetDone", { defaultValue: "Reset to default." }),
      );
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  async function handleMove(target: string) {
    if (!snapshot) return;
    const values = { size: formatBytes(snapshot.currentHubSizeBytes), from: snapshot.effectiveHubPath, to: target };
    // The folder every Hugging Face program uses, or the one HF_HOME names for all of them. Not one chosen in this app.
    const shared = !snapshot.configuredPath || snapshot.effectivePath === snapshot.defaultPath;
    const others = deleteOld && shared
      ? `\n\n${t("modelStoragePanel.moveConfirmShared", {
        from: values.from,
        defaultValue: "{from} is the shared Hugging Face folder. Other programs on this computer that use it will no longer find these models and may download them again.",
      })}`
      : "";
    const confirmed = await appConfirmAction(
      (deleteOld
        ? t("modelStoragePanel.moveConfirmDelete", {
          ...values,
          defaultValue: "Move {size} of models from {from} to {to}?\n\nThe models are copied and every copy is checked. Only then are the old copies in {from} deleted for good. If anything goes wrong, or you cancel, nothing is deleted.\n\nOn a spinning HDD this can take 15-45 min for 100 GB. Downloads wait until you have restarted the backend.",
        })
        : t("modelStoragePanel.moveConfirmKeep", {
          ...values,
          defaultValue: "Copy {size} of models from {from} to {to}, and use the new folder from the next start?\n\nEvery copy is checked. The old copies stay, so the models take up the space twice until you delete them yourself.\n\nOn a spinning HDD this can take 15-45 min for 100 GB. Downloads wait until you have restarted the backend.",
        })) + others,
      "move",
    );
    if (!confirmed) return;
    setStartingMove(true);
    setError(null);
    try {
      const job = await startModelMove(target, deleteOld);
      setSnapshot((prev) => (prev ? { ...prev, moveJob: job } : prev));
      setResetAsked(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingMove(false);
    }
  }

  const configuredPath = snapshot?.configuredPath ?? "";
  const pathDirty = draftPath.trim() !== configuredPath;
  const moveDone = moveJob?.phase === "done";
  // After a move the backend still looks at the folder the models left: only a restart makes another change safe.
  const moveHolds = moveActive || moveDone;
  const showMoveButton = !!snapshot?.hasModels && !moveHolds && pathDirty && draftPath.trim() !== "";
  // An emptied field stands for the default folder too. Back there the models of this folder are not found (MS-04).
  const toDefault = resetAsked || (pathDirty && draftPath.trim() === "");
  const askReset = !!snapshot?.hasModels && !moveHolds && toDefault && snapshot.effectivePath !== snapshot.defaultPath;

  return (
    <Panel
      title={t("panels.modelStorage", { defaultValue: "Model storage" })}
      subtitle={t("panels.modelStorageSubtitle", {
        defaultValue: "Redirect Hugging Face model downloads to a different drive. Useful when your system drive is filling up with 14-100 GB image and video checkpoints.",
      })}
    >
      {!snapshot && loading ? (
        <p className="muted-text">{t("modelStoragePanel.reading", { defaultValue: "Reading storage info..." })}</p>
      ) : null}

      {!snapshot && !loading && !error ? (
        <p className="muted-text">
          {backendOnline
            ? t("modelStoragePanel.loading", { defaultValue: "Loading storage info..." })
            : t("modelStoragePanel.backendOffline", { defaultValue: "The backend is not answering, so storage cannot be changed. It fills in when the backend is back." })}
        </p>
      ) : null}

      {error ? (
        <p className="muted-text" style={{ color: "var(--red-2)" }}>{error}</p>
      ) : null}

      {snapshot ? (
        <div className="control-stack">
          {missing ? (
            <div className="callout warning" data-testid="data-notice-missingModelFolder">
              <DataNoticeText notice={missing} />
            </div>
          ) : null}
          <div className="field-label-row">
            <label className="field-label">{t("modelStoragePanel.currentLocation", { defaultValue: "Current cache location" })}</label>
          </div>
          <div className="directory-add-row">
            <input
              className="text-input directory-add-path mono-text"
              type="text"
              readOnly
              aria-label={t("modelStoragePanel.currentLocation", { defaultValue: "Current cache location" })}
              value={snapshot.effectiveHubPath}
            />
            <span className="badge muted">{t("modelStoragePanel.inCache", { size: formatBytes(snapshot.currentHubSizeBytes), defaultValue: "{size} in cache" })}</span>
            <span className="badge muted">{t("modelStoragePanel.free", { size: formatBytes(snapshot.currentFreeBytes), defaultValue: "{size} free" })}</span>
          </div>

          <div className="field-label-row" style={{ marginTop: 14 }}>
            <label className="field-label">{t("modelStoragePanel.overridePath", { defaultValue: "Override path (requires restart)" })}</label>
            {snapshot.usesDefault ? <span className="badge muted">{t("modelStoragePanel.usingDefault", { defaultValue: "using default" })}</span> : null}
          </div>
          <div className="directory-add-row">
            <input
              className="text-input directory-add-path mono-text"
              type="text"
              placeholder={folderExample(platform, "huggingface", true)}
              aria-label={t("modelStoragePanel.overridePath", { defaultValue: "Override path (requires restart)" })}
              value={draftPath}
              onChange={(event) => changeDraft(event.target.value)}
              disabled={saving || moveHolds}
            />
            <button
              className="secondary-button"
              type="button"
              onClick={() => void handleBrowse()}
              disabled={saving || moveHolds}
            >
              {t("modelStoragePanel.browse", { defaultValue: "Browse..." })}
            </button>
            <button
              className="primary-button"
              type="button"
              onClick={() => void handleSaveAndRestart()}
              disabled={saving || moveHolds || !pathDirty || askReset || Boolean(busyAction)}
            >
              {saving
                ? t("modelStoragePanel.saving", { defaultValue: "Saving..." })
                : t("settingsTab.saveAndRestart", { defaultValue: "Save and restart" })}
            </button>
            <button
              className="secondary-button"
              type="button"
              onClick={() => {
                if (!snapshot.hasModels || snapshot.effectivePath === snapshot.defaultPath) void handleReset();
                else {
                  changeDraft(configuredPath);
                  setResetAsked(true);
                }
              }}
              disabled={saving || moveHolds || snapshot.usesDefault}
            >
              {t("modelStoragePanel.resetToDefault", { defaultValue: "Reset to default" })}
            </button>
          </div>

          {savedMessage ? (
            <p className="help-text" style={{ color: "var(--green-1)" }}>{savedMessage}</p>
          ) : null}
          {snapshot.restartRequired && !pathDirty && !moveDone ? (
            <div className="button-row" style={{ marginTop: 4 }}>
              <button
                className="secondary-button"
                type="button"
                onClick={() => onRestartServer()}
                disabled={Boolean(busyAction) || loading}
              >
                {busyAction === "Restarting server..."
                  ? t("modelStoragePanel.restarting", { defaultValue: "Restarting..." })
                  : t("modelStoragePanel.restartBackendNow", { defaultValue: "Restart backend now" })}
              </button>
            </div>
          ) : null}

          {showMoveButton || askReset ? (
            <div style={{ marginTop: 14 }} data-testid={askReset ? "model-folder-reset" : "model-folder-move"}>
              <p className="help-text" style={{ margin: "0 0 6px" }} role={askReset ? "status" : undefined}>
                {askReset
                  ? t("modelFolder.resetAsk", {
                    size: formatBytes(snapshot.currentHubSizeBytes),
                    defaultValue: "The folder in use holds {size} of models. The app does not find them from the default folder: move them there, or reset without them and choose this folder again when you need them.",
                  })
                  : t("modelStoragePanel.moveHint", {
                    size: formatBytes(snapshot.currentHubSizeBytes),
                    defaultValue: "You have {size} of models at the old location. Move them so they keep working from the new path. On a spinning HDD, budget ~1 minute per 6 GB.",
                  })}
              </p>
              <label className="check-row" style={{ margin: "0 0 8px" }}>
                <input type="checkbox" checked={deleteOld} onChange={(event) => setDeleteOld(event.target.checked)} />
                <span>{t("modelStoragePanel.deleteOld", { defaultValue: "Delete the old copies once every new one has been checked" })}</span>
              </label>
              <div className="button-row">
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => void handleMove(askReset ? snapshot.defaultPath : draftPath.trim())}
                  disabled={startingMove || saving || !backendOnline}
                >
                  {startingMove
                    ? t("modelStoragePanel.starting", { defaultValue: "Starting..." })
                    : askReset
                      ? t("modelFolder.resetMove", { defaultValue: "Move the models to the default folder" })
                      : t("modelStoragePanel.moveModels", { defaultValue: "Move existing models to new path" })}
                </button>
                {askReset ? (
                  <>
                    <button className="secondary-button" type="button" onClick={() => void handleReset()} disabled={startingMove || saving}>
                      {t("modelFolder.resetOnly", { defaultValue: "Reset without moving" })}
                    </button>
                    <button className="secondary-button" type="button" onClick={() => changeDraft(configuredPath)} disabled={startingMove || saving}>
                      {t("actions.cancel", { defaultValue: "Cancel" })}
                    </button>
                  </>
                ) : null}
              </div>
            </div>
          ) : null}

          <div className="field-label-row" style={{ marginTop: 14 }}>
            <label className="field-label">{t("modelStoragePanel.sharedDir", { defaultValue: "Shared models folder" })}</label>
          </div>
          <p className="help-text" style={{ margin: "0 0 6px" }}>
            {t("modelStoragePanel.sharedHint", {
              defaultValue: "Used by Link to shared folder, which links a GGUF into <publisher>/<model>/ here without copying it. Keep it on the same drive as your models.",
            })}
          </p>
          <div className="directory-add-row">
            <input
              className="text-input directory-add-path mono-text"
              type="text"
              placeholder={folderExample(platform, "shared-models")}
              aria-label={t("modelStoragePanel.sharedDir", { defaultValue: "Shared models folder" })}
              value={lmDraft ?? snapshot.lmstudioDir ?? ""}
              onChange={(event) => setLmDraft(event.target.value)}
              onBlur={() => saveSharedDir(lmDraft)}
              onKeyDown={(event) => {
                if (event.key === "Enter") saveSharedDir(lmDraft);
                if (event.key === "Escape") setLmDraft(null);
              }}
              aria-invalid={notes.sharedDir?.status === "error" || undefined}
              disabled={lmSaving}
            />
            <button
              className="secondary-button"
              type="button"
              onClick={async () => {
                const next = await onPickDirectory(lmDraft ?? snapshot.lmstudioDir ?? "");
                if (next) saveSharedDir(next);
              }}
              disabled={lmSaving}
            >
              {t("modelStoragePanel.browse", { defaultValue: "Browse..." })}
            </button>
          </div>
          <SaveNote state={notes.sharedDir} testId="shared-dir-note" />

          {moveJob && moveJob.phase !== "idle" ? (
            <ModelMoveStatus
              job={moveJob}
              onJob={(job) => setSnapshot((prev) => (prev ? { ...prev, moveJob: job } : prev))}
              onRestartServer={onRestartServer}
              busyAction={busyAction}
            />
          ) : null}
        </div>
      ) : null}
    </Panel>
  );
}
