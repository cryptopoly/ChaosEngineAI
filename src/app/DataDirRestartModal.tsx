import { useId, useRef } from "react";
import { useTranslation } from "react-i18next";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { checkBackend } from "../api";
import { confirmRestart } from "../features/server/restartConfirm";
import { backdropDismiss } from "../utils/backdropDismiss";
import { DataNoticesDialog } from "./DataNoticesDialog";
import type { useSettings, useWorkspace } from "../hooks";

type WorkspaceHook = ReturnType<typeof useWorkspace>;

/** "Restart required" prompt shown after the data directory changes. */
export function DataDirRestartModal({
  dataDirRestartPrompt,
  setDataDirRestartPrompt,
  setBusyAction,
  setBackendOnline,
  setError,
  refreshWorkspace,
  activeChatId,
}: {
  dataDirRestartPrompt: ReturnType<typeof useSettings>["dataDirRestartPrompt"];
  setDataDirRestartPrompt: ReturnType<typeof useSettings>["setDataDirRestartPrompt"];
  setBusyAction: WorkspaceHook["setBusyAction"];
  setBackendOnline: WorkspaceHook["setBackendOnline"];
  setError: (msg: string | null) => void;
  refreshWorkspace: WorkspaceHook["refreshWorkspace"];
  activeChatId: string;
}) {
  const { t: tCommon } = useTranslation("common");
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useDialogFocus(dialogRef, { active: Boolean(dataDirRestartPrompt), onEscape: () => setDataDirRestartPrompt(null) });
  // Mounted here because this window is always there: what happened to the user's files is said when the app opens.
  if (!dataDirRestartPrompt) return <DataNoticesDialog />;
  return (
    <div className="modal-overlay" {...backdropDismiss(() => setDataDirRestartPrompt(null))}>
      <div ref={dialogRef} className="modal-content" role="dialog" aria-modal="true" aria-labelledby={titleId} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header"><h3 id={titleId}>{tCommon("dataDirRestart.title", { defaultValue: "Restart required" })}</h3></div>
        <div className="modal-body">
          <p>{tCommon("dataDirRestart.body", { defaultValue: "The data directory has been changed. ChaosEngineAI needs to restart the backend to start reading and writing files in the new location." })}</p>
          <p>{dataDirRestartPrompt.migration?.kept?.includes("chat-sessions.json")
            ? tCommon("dataDirRestart.chatsStay", { defaultValue: "The new folder has chats of its own, so the app shows those after the restart. Your current chats, and any you write before the restart, stay in the old folder. Nothing is deleted." })
            : tCommon("dataDirRestart.untilRestart", { defaultValue: "Chats and changes you make before the restart are brought over too. The old copies stay where they are." })}</p>
          {dataDirRestartPrompt.migration ? (
            <div className="control-stack">
              <p className="mono-text">{tCommon("dataDirRestart.from", { path: dataDirRestartPrompt.migration.from, defaultValue: "From: {path}" })}</p>
              <p className="mono-text">{tCommon("dataDirRestart.to", { path: dataDirRestartPrompt.migration.to, defaultValue: "To: {path}" })}</p>
              {dataDirRestartPrompt.migration.copied.length > 0 ? <p>{tCommon("dataDirRestart.copied", { items: dataDirRestartPrompt.migration.copied.join(", "), defaultValue: "Copied: {items}" })}</p> : null}
              {dataDirRestartPrompt.migration.kept?.length ? <p>{tCommon("dataDirRestart.skipped", { items: dataDirRestartPrompt.migration.kept.join(", "), defaultValue: "Not replaced, because the new folder already has them: {items}" })}</p> : null}
              {dataDirRestartPrompt.migration.leftBehind?.length ? (
                <>
                  <p>{tCommon("dataDirRestart.leftBehind", { defaultValue: "Not copied: generated images and videos, film exports and render caches, agent uploads and model files stay in the old folder. Copy these folders yourself if you want them in the new place:" })}</p>
                  {dataDirRestartPrompt.migration.leftBehind.map((path) => <p className="mono-text" key={path}>{path}</p>)}
                </>
              ) : null}
            </div>
          ) : null}
        </div>
        <div className="modal-footer">
          <button className="secondary-button" type="button" onClick={() => setDataDirRestartPrompt(null)}>{tCommon("dataDirRestart.notNow", { defaultValue: "Not now" })}</button>
          <button className="primary-button" type="button" onClick={async () => {
            if (!(await confirmRestart())) return;
            setDataDirRestartPrompt(null);
            setBusyAction(tCommon("dataDirRestart.restarting", { defaultValue: "Restarting backend..." }));
            try {
              const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
              await tauriInvoke("restart_backend_sidecar");
              // Backend may still be starting — retry until healthy.
              let online = await checkBackend();
              if (!online) {
                for (let i = 0; i < 5; i++) {
                  await new Promise((r) => setTimeout(r, 2000));
                  online = await checkBackend();
                  if (online) break;
                }
              }
              if (online) {
                setBackendOnline(true);
                await refreshWorkspace(activeChatId || undefined);
              } else {
                setError(tCommon("dataDirRestart.notBackOnline", { defaultValue: "Backend did not come back online after restart." }));
              }
            } catch (err) {
              setError(err instanceof Error ? err.message : tCommon("dataDirRestart.failed", { defaultValue: "Failed to restart backend." }));
            } finally {
              setBusyAction(null);
            }
          }}>{tCommon("dataDirRestart.confirm", { defaultValue: "OK, restart now" })}</button>
        </div>
      </div>
    </div>
  );
}
