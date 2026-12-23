/** Settings > Storage: how the move of the model folder goes, its Cancel button, and what it did (BC-04). */

import { useEffect, useRef, useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { cancelModelMove, getModelMoveStatus, type ModelMoveJobState } from "../../api/admin";
import { formatBytes } from "../../utils/format";

const CANCELLABLE: ModelMoveJobState["phase"][] = ["preflight", "copying", "verifying"];

export function isMoveActive(job: ModelMoveJobState): boolean {
  return CANCELLABLE.includes(job.phase) || job.phase === "saving" || job.phase === "cleanup";
}

function phaseTitle(phase: ModelMoveJobState["phase"], t: TFunction<"common">): string {
  switch (phase) {
    case "preflight":
      return t("modelStoragePanel.phase.preflight", { defaultValue: "Checking sizes + free space" });
    case "copying":
      return t("modelStoragePanel.phase.copying", { defaultValue: "Copying" });
    case "verifying":
      return t("modelStoragePanel.phase.verifying", { defaultValue: "Checking the copies" });
    case "saving":
      return t("modelStoragePanel.phase.saving", { defaultValue: "Saving the new path" });
    case "cleanup":
      return t("modelStoragePanel.phase.cleanup", { defaultValue: "Removing old copy" });
    case "done":
      return t("modelStoragePanel.phase.done", { defaultValue: "Done" });
    case "cancelled":
      return t("modelStoragePanel.phase.cancelled", { defaultValue: "Cancelled" });
    case "error":
      return t("modelStoragePanel.phase.error", { defaultValue: "Failed" });
    default:
      return "";
  }
}

function errorText(code: ModelMoveJobState["errorCode"], t: TFunction<"common">): string {
  switch (code) {
    case "noSpace":
      return t("modelStoragePanel.moveError.noSpace", { defaultValue: "There is not enough free space at the new place." });
    case "changed":
      return t("modelStoragePanel.moveError.changed", { defaultValue: "The models changed while they were being copied. Let downloads and other programs that use them finish, then move again." });
    case "conflict":
      return t("modelStoragePanel.moveError.conflict", { defaultValue: "The new folder already holds other versions of these models. Choose an empty folder." });
    case "noLinks":
      return t("modelStoragePanel.moveError.noLinks", { defaultValue: "The drive cannot hold the links the model folder is built from (exFAT and some network drives cannot). Choose a folder on another drive." });
    default:
      return t("modelStoragePanel.moveError.other", { defaultValue: "The move stopped." });
  }
}

// The move worker runs in a background thread; we poll at 1 Hz while the
// job is active to surface per-file progress. Stops polling when the job
// ends — no point hammering the API after that.
export function useMoveJobPoll(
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

function Names({ names }: { names: string[] }) {
  const { t } = useTranslation("common");
  return (
    <>
      {names.slice(0, 10).map((name) => <p className="mono-text" key={name}>{name}</p>)}
      {names.length > 10 ? (
        <p>{t("modelStoragePanel.oldLeftMore", { count: names.length - 10, defaultValue: "and {count, number} more" })}</p>
      ) : null}
    </>
  );
}

export function ModelMoveStatus({ job, onJob, onRestartServer, busyAction }: {
  job: ModelMoveJobState;
  onJob: (job: ModelMoveJobState) => void;
  onRestartServer: () => void;
  busyAction: string | null;
}) {
  const { t } = useTranslation("common");
  const [cancelling, setCancelling] = useState(false);
  const active = isMoveActive(job);

  async function cancel() {
    setCancelling(true);
    try {
      onJob((await cancelModelMove()).moveJob);
    } catch {
      // The next status answer says how it stands.
      setCancelling(false);
    }
  }

  return (
    <div className="callout image-callout" style={{ marginTop: 14 }} data-testid="model-move">
      <div className="field-label-row">
        <strong>{phaseTitle(job.phase, t)}</strong>
        {active ? <span className="badge muted">{job.percent.toFixed(1)}%</span> : null}
      </div>
      {active && job.destinationPath ? <p className="mono-text" style={{ margin: "4px 0" }}>{job.destinationPath}</p> : null}
      {active ? (
        <>
          <div className="progress-bar" style={{ margin: "6px 0" }}>
            <div className="progress-bar-fill" style={{ width: `${Math.max(1, Math.min(100, job.percent))}%` }} />
          </div>
          <p className="muted-text" style={{ fontSize: 12 }}>
            {formatBytes(job.bytesCopied)} / {formatBytes(job.bytesTotal)} ·
            {" "}{t("modelStoragePanel.filesProgress", {
              copied: job.filesCopied.toLocaleString(),
              total: job.filesTotal.toLocaleString(),
              defaultValue: "{copied} / {total} files",
            })}
            {job.currentEntry ? <> · <code>{job.currentEntry}</code></> : null}
          </p>
        </>
      ) : null}
      {CANCELLABLE.includes(job.phase) ? (
        <div className="button-row">
          <button className="secondary-button" type="button" onClick={() => void cancel()} disabled={cancelling}>
            {cancelling
              ? t("modelStoragePanel.cancelling", { defaultValue: "Cancelling..." })
              : t("actions.cancel", { defaultValue: "Cancel" })}
          </button>
        </div>
      ) : null}
      {job.phase === "done" ? (
        <>
          <p>{t("modelStoragePanel.moveDone", {
            size: formatBytes(job.bytesTotal),
            path: job.destinationPath ?? "",
            defaultValue: "{size} of models are in {path}. Restart the backend to use them there; downloads wait until then.",
          })}</p>
          {!job.deleteSource ? (
            <p>{t("modelStoragePanel.oldKept", { path: job.sourcePath ?? "", defaultValue: "The old copies are still in {path}." })}</p>
          ) : job.leftBehind.length > 0 ? (
            <>
              <p>{t("modelStoragePanel.oldLeft", { path: job.sourcePath ?? "", defaultValue: "The old copies were deleted, except for these in {path}, because they changed, were in use, lie behind a link, or a link in your shared models folder leads to them:" })}</p>
              <Names names={job.leftBehind} />
            </>
          ) : (
            <p>{t("modelStoragePanel.oldDeleted", { path: job.sourcePath ?? "", defaultValue: "The old copies in {path} were deleted." })}</p>
          )}
          {job.notMoved.length > 0 ? (
            <div data-testid="model-move-not-moved">
              <p>{t("modelStoragePanel.notMoved", { path: job.sourcePath ?? "", defaultValue: "These are not Hugging Face downloads, so they were not moved. They are still in {path}. If they are models, add that folder under Model directories so the app still finds them:" })}</p>
              <Names names={job.notMoved} />
            </div>
          ) : null}
          <div className="button-row">
            <button className="secondary-button" type="button" onClick={() => onRestartServer()} disabled={Boolean(busyAction)}>
              {busyAction === "Restarting server..."
                ? t("modelStoragePanel.restarting", { defaultValue: "Restarting..." })
                : t("modelStoragePanel.restartBackend", { defaultValue: "Restart backend" })}
            </button>
          </div>
        </>
      ) : null}
      {job.phase === "error" ? <p>{errorText(job.errorCode, t)}</p> : null}
      {job.phase === "error" || job.phase === "cancelled" ? (
        <p>{t("modelStoragePanel.nothingDeleted", { defaultValue: "Nothing was deleted, and the app still uses the old folder. If you move again to the same place, it goes on from what was copied." })}</p>
      ) : null}
      {job.phase === "error" && job.error ? (
        <p className="mono-text" style={{ color: "var(--red-2)", fontSize: 12 }}>{job.error}</p>
      ) : null}
    </div>
  );
}
