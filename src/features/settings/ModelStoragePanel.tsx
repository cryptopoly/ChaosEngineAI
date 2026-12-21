import { useCallback, useEffect, useRef, useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import {
  getModelMoveStatus,
  getStorageSettings,
  startModelMove,
  updateHfCachePath,
  updateSharedModelsDir,
  type ModelMoveJobState,
  type StorageSettingsSnapshot,
} from "../../api";
import { appConfirmAction } from "../../utils/appConfirm";
import { SaveNote, useSaveNotes } from "./saveNote";

export interface ModelStoragePanelProps {
  backendOnline: boolean;
  onRestartServer: () => void;
  busyAction: string | null;
  onPickDirectory: (currentPath?: string) => Promise<string | null>;
}

// Formats bytes as GB/MB/KB — same units we use everywhere else. Unlike
// ``fmtBytes`` in DiagnosticsPanel this one returns a friendlier "—" for
// missing values so the panel's stat rows always have something to render.
function fmtBytes(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 2)} ${units[unit]}`;
}

function fmtPhase(phase: ModelMoveJobState["phase"], t: TFunction<"common">): string {
  switch (phase) {
    case "preflight":
      return t("modelStoragePanel.phase.preflight", { defaultValue: "Checking sizes + free space" });
    case "copying":
      return t("modelStoragePanel.phase.copying", { defaultValue: "Copying" });
    case "cleanup":
      return t("modelStoragePanel.phase.cleanup", { defaultValue: "Removing old copy" });
    case "done":
      return t("modelStoragePanel.phase.done", { defaultValue: "Done" });
    case "error":
      return t("modelStoragePanel.phase.error", { defaultValue: "Failed" });
    default:
      return "";
  }
}

// The move worker runs in a background thread; we poll at 1 Hz while the
// job is active to surface per-file progress. Stops polling when the job
// reaches ``done`` or ``error`` — no point hammering the API after that.
function useMoveJobPoll(
  active: boolean,
  onUpdate: (job: ModelMoveJobState) => void,
) {
  const activeRef = useRef(active);
  activeRef.current = active;
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const tick = async () => {
      try {
        const job = await getModelMoveStatus();
        if (cancelled) return;
        onUpdate(job);
      } catch {
        // Transient network / auth — swallow and try again next tick.
      }
    };
    void tick();
    const handle = window.setInterval(() => {
      if (cancelled || !activeRef.current) return;
      void tick();
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active]);
}

export function ModelStoragePanel({
  backendOnline,
  onRestartServer,
  busyAction,
  onPickDirectory,
}: ModelStoragePanelProps) {
  const { t } = useTranslation("common");
  const [snapshot, setSnapshot] = useState<StorageSettingsSnapshot | null>(null);
  const [draftPath, setDraftPath] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedMessage, setSavedMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [startingMove, setStartingMove] = useState(false);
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

  useEffect(() => {
    if (backendOnline && snapshot === null) {
      void refresh();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline]);

  const moveJob = snapshot?.moveJob;
  const moveActive =
    moveJob !== undefined
    && (moveJob.phase === "preflight"
      || moveJob.phase === "copying"
      || moveJob.phase === "cleanup");

  // Poll the job state while it's running so the progress bar keeps moving
  // without the user having to click refresh.
  useMoveJobPoll(moveActive, (job) => {
    setSnapshot((prev) => (prev ? { ...prev, moveJob: job } : prev));
  });

  async function handleBrowse() {
    const next = await onPickDirectory(draftPath);
    if (next) setDraftPath(next);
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

  async function handleMove() {
    if (!snapshot) return;
    const target = (draftPath || snapshot.configuredPath || "").trim();
    if (!target) {
      setError(t("modelStoragePanel.destinationRequired", { defaultValue: "Set a destination path first (type or Browse above)." }));
      return;
    }
    const bytes = snapshot.currentHubSizeBytes;
    const confirmed = await appConfirmAction(
      t("modelStoragePanel.moveConfirm", {
        size: fmtBytes(bytes),
        from: snapshot.effectiveHubPath,
        to: target,
        defaultValue: "Move {size} of models from {from} to {to}?\n\nThe source tree will be deleted after a successful copy. On a spinning HDD this can take 15-45 min for 100 GB.\n\nClose any running generations before starting.",
      }),
      "move",
    );
    if (!confirmed) return;
    setStartingMove(true);
    setError(null);
    try {
      const job = await startModelMove(target, true);
      setSnapshot((prev) => (prev ? { ...prev, moveJob: job } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingMove(false);
    }
  }

  const configuredPath = snapshot?.configuredPath ?? "";
  const effectivePath = snapshot?.effectivePath ?? "";
  const restartRequired =
    !!snapshot
    && draftPath.trim() === configuredPath
    && configuredPath !== ""
    && effectivePath !== ""
    && !effectivePath.startsWith(configuredPath)
    && !configuredPath.startsWith(effectivePath);
  const pathDirty = draftPath.trim() !== configuredPath;
  const moveDone = moveJob?.phase === "done";
  const moveError = moveJob?.phase === "error";
  const showMoveButton =
    !!snapshot
    && snapshot.currentHubSizeBytes > 0
    && !moveActive
    && pathDirty;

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
            <span className="badge muted">{t("modelStoragePanel.inCache", { size: fmtBytes(snapshot.currentHubSizeBytes), defaultValue: "{size} in cache" })}</span>
            <span className="badge muted">{t("modelStoragePanel.free", { size: fmtBytes(snapshot.currentFreeBytes), defaultValue: "{size} free" })}</span>
          </div>

          <div className="field-label-row" style={{ marginTop: 14 }}>
            <label className="field-label">{t("modelStoragePanel.overridePath", { defaultValue: "Override path (requires restart)" })}</label>
            {!configuredPath ? <span className="badge muted">{t("modelStoragePanel.usingDefault", { defaultValue: "using default" })}</span> : null}
          </div>
          <div className="directory-add-row">
            <input
              className="text-input directory-add-path mono-text"
              type="text"
              placeholder="D:\AI\huggingface or ~/ai-models"
              aria-label={t("modelStoragePanel.overridePath", { defaultValue: "Override path (requires restart)" })}
              value={draftPath}
              onChange={(event) => setDraftPath(event.target.value)}
              disabled={saving || moveActive}
            />
            <button
              className="secondary-button"
              type="button"
              onClick={() => void handleBrowse()}
              disabled={saving || moveActive}
            >
              {t("modelStoragePanel.browse", { defaultValue: "Browse..." })}
            </button>
            <button
              className="primary-button"
              type="button"
              onClick={() => void handleSaveAndRestart()}
              disabled={saving || moveActive || !pathDirty || Boolean(busyAction)}
            >
              {saving
                ? t("modelStoragePanel.saving", { defaultValue: "Saving..." })
                : t("settingsTab.saveAndRestart", { defaultValue: "Save and restart" })}
            </button>
            <button
              className="secondary-button"
              type="button"
              onClick={() => void handleReset()}
              disabled={saving || moveActive || !configuredPath}
            >
              {t("modelStoragePanel.resetToDefault", { defaultValue: "Reset to default" })}
            </button>
          </div>

          {savedMessage ? (
            <p className="help-text" style={{ color: "var(--green-1)" }}>{savedMessage}</p>
          ) : null}
          {restartRequired ? (
            <div className="button-row" style={{ marginTop: 4 }}>
              <button
                className="secondary-button"
                type="button"
                onClick={() => onRestartServer()}
                disabled={Boolean(busyAction)}
              >
                {busyAction === "Restarting server..."
                  ? t("modelStoragePanel.restarting", { defaultValue: "Restarting..." })
                  : t("modelStoragePanel.restartBackendNow", { defaultValue: "Restart backend now" })}
              </button>
            </div>
          ) : null}

          {showMoveButton ? (
            <div style={{ marginTop: 14 }}>
              <p className="help-text" style={{ margin: "0 0 6px" }}>
                {t("modelStoragePanel.moveHint", {
                  size: fmtBytes(snapshot.currentHubSizeBytes),
                  defaultValue: "You have {size} of models at the old location. Move them so they keep working from the new path. On a spinning HDD, budget ~1 minute per 6 GB.",
                })}
              </p>
              <div className="button-row">
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => void handleMove()}
                  disabled={startingMove || !backendOnline}
                >
                  {startingMove
                    ? t("modelStoragePanel.starting", { defaultValue: "Starting..." })
                    : t("modelStoragePanel.moveModels", { defaultValue: "Move existing models to new path" })}
                </button>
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
              placeholder="~/shared-models"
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

          {moveJob && (moveActive || moveDone || moveError) ? (
            <div className="callout image-callout" style={{ marginTop: 14 }}>
              <div className="field-label-row">
                <strong>{fmtPhase(moveJob.phase, t)}</strong>
                {moveActive ? (
                  <span className="badge muted">{moveJob.percent.toFixed(1)}%</span>
                ) : null}
              </div>
              <p className="muted-text" style={{ margin: "4px 0" }}>{moveJob.message}</p>
              {moveActive ? (
                <>
                  <div className="progress-bar" style={{ margin: "6px 0" }}>
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${Math.max(1, Math.min(100, moveJob.percent))}%` }}
                    />
                  </div>
                  <p className="muted-text" style={{ fontSize: 12 }}>
                    {fmtBytes(moveJob.bytesCopied)} / {fmtBytes(moveJob.bytesTotal)} ·
                    {" "}{t("modelStoragePanel.filesProgress", {
                      copied: moveJob.filesCopied.toLocaleString(),
                      total: moveJob.filesTotal.toLocaleString(),
                      defaultValue: "{copied} / {total} files",
                    })}
                    {moveJob.currentEntry ? <> · <code>{moveJob.currentEntry}</code></> : null}
                  </p>
                </>
              ) : null}
              {moveDone ? (
                <div className="button-row">
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={() => onRestartServer()}
                    disabled={Boolean(busyAction)}
                  >
                    {busyAction === "Restarting server..."
                      ? t("modelStoragePanel.restarting", { defaultValue: "Restarting..." })
                      : t("modelStoragePanel.restartBackend", { defaultValue: "Restart backend" })}
                  </button>
                </div>
              ) : null}
              {moveError && moveJob.error ? (
                <p className="mono-text" style={{ color: "var(--red-2)", fontSize: 12 }}>
                  {moveJob.error}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </Panel>
  );
}
