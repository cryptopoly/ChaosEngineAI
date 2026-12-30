import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { GpuBanner } from "./GpuBanner";
import { SavedFileNotice } from "./SavedFileNotice";
import { backendOfflineKind, canRestartBackend } from "./backendOffline";
import type { useCudaTorchInstall, useGpuStatus, useWorkspace } from "../hooks";
import { LLAMA_SERVER_TOO_OLD } from "../hooks/useWorkspace";
import type { TauriBackendInfo } from "../types";

type CudaTorch = ReturnType<typeof useCudaTorchInstall>;
type WorkspaceHook = ReturnType<typeof useWorkspace>;

/** GPU notice, backend-offline notice, chats-not-saved notice, error banner (with llama.cpp rebuild action) and rebuild output. */
export function StatusBanners({
  gpuStatus,
  cudaTorchResult,
  installingCudaTorch,
  handleInstallCudaTorch,
  error,
  onDismissError,
  rebuildingLlama,
  handleRebuildLlamaCpp,
  rebuildOutput,
  setRebuildOutput,
  backendOffline = false,
  chatsNotSaved = false,
  backendInfo = null,
  onRestartBackend,
  restartBusy = false,
  engineStopped = null,
}: {
  gpuStatus: ReturnType<typeof useGpuStatus>;
  cudaTorchResult: CudaTorch["cudaTorchResult"];
  installingCudaTorch: CudaTorch["installingCudaTorch"];
  handleInstallCudaTorch: CudaTorch["handleInstallCudaTorch"];
  error: WorkspaceHook["error"];
  /** Clears the error banner (it also clears when the tab changes and when the next action begins). */
  onDismissError?: () => void;
  rebuildingLlama: WorkspaceHook["rebuildingLlama"];
  handleRebuildLlamaCpp: WorkspaceHook["handleRebuildLlamaCpp"];
  rebuildOutput: WorkspaceHook["rebuildOutput"];
  setRebuildOutput: WorkspaceHook["setRebuildOutput"];
  /** The backend stopped answering after the app had loaded. */
  backendOffline?: boolean;
  /** Chats cannot be saved: said until a save works again, so it has no Dismiss (CHAT-02). */
  chatsNotSaved?: boolean;
  /** The shell's latest view of the sidecar; says whether a restart is coming. */
  backendInfo?: TauriBackendInfo | null;
  onRestartBackend?: () => void;
  /** Another action (a restart among them) is running. */
  restartBusy?: boolean;
  /** The chat model's engine ended by itself: the notice with its "Load again". */
  engineStopped?: ReactNode;
}) {
  const { t: tCommon } = useTranslation("common");
  return (
    <div className="workspace-status-stack">
      {gpuStatus.showBanner && gpuStatus.status ? (
        <GpuBanner
          onDismiss={gpuStatus.dismiss}
          cudaTorchResult={cudaTorchResult}
          installingCudaTorch={installingCudaTorch}
          handleInstallCudaTorch={handleInstallCudaTorch}
        />
      ) : null}
      {gpuStatus.status?.driverRestartNeeded ? (
        <div className="notice-banner warn-banner" role="status">
          {tCommon("gpuBanner.driverRestart", {
            defaultValue: "The NVIDIA driver was updated. Restart the computer to use the graphics card again.",
          })}
        </div>
      ) : null}
      {/* Without this the only sign of a stopped backend was the small badge at the foot of the sidebar,
          which sits inside the closed drawer below 1180 px; most pages kept showing their last data. */}
      {backendOffline ? (
        <BackendOfflineBanner info={backendInfo} onRestart={onRestartBackend} busy={restartBusy} />
      ) : null}
      {chatsNotSaved ? (
        <div className="notice-banner warn-banner" role="status">
          {tCommon("chat:replyFailed.notSaved", {
            defaultValue: "Your chats cannot be saved. The disk may be full. Free some space before you close the app.",
          })}
        </div>
      ) : null}
      {engineStopped}
      {error ? (
        <div className="notice-banner error-banner" role="alert">
          <span>{error}</span>
          {/* The rebuild runs the source checkout's update script, so it exists only in a dev build. */}
          {import.meta.env.DEV && error.includes(LLAMA_SERVER_TOO_OLD) ? (
            <button className="primary-button" type="button" disabled={rebuildingLlama} onClick={() => void handleRebuildLlamaCpp()}>
              {rebuildingLlama
                ? tCommon("llamaRebuild.rebuilding", { defaultValue: "Rebuilding llama.cpp..." })
                : tCommon("llamaRebuild.rebuild", { defaultValue: "Rebuild llama.cpp" })}
            </button>
          ) : null}
          {onDismissError ? (
            <button className="secondary-button" type="button" onClick={onDismissError}>
              {tCommon("actions.dismiss", { defaultValue: "Dismiss" })}
            </button>
          ) : null}
        </div>
      ) : null}
      <SavedFileNotice />
      {rebuildOutput ? (
        <div className="notice-banner">
          <pre className="mono-text rebuild-output">{rebuildOutput.slice(-2000)}</pre>
          <button className="secondary-button" type="button" onClick={() => setRebuildOutput(null)}>{tCommon("actions.dismiss", { defaultValue: "Dismiss" })}</button>
        </div>
      ) : null}
    </div>
  );
}

/** B1410: says "reconnects by itself" only while the shell is starting the backend again. */
function BackendOfflineBanner({
  info,
  onRestart,
  busy,
}: {
  info: TauriBackendInfo | null;
  onRestart?: () => void;
  busy: boolean;
}) {
  const { t: tCommon } = useTranslation("common");
  const kind = backendOfflineKind(info, Boolean(import.meta.env.VITE_CHAOSENGINE_API_BASE));
  const key = (name: string) => `statusBanners.backendOffline.${name}`;
  const notAnswering = tCommon(key("title"), { defaultValue: "The backend is not answering." });
  const title = {
    restarting: tCommon(key("restartingTitle"), { defaultValue: "The backend stopped and is being started again." }),
    gaveUp: tCommon(key("gaveUpTitle"), { defaultValue: "The backend stopped and was not started again." }),
    stopped: tCommon(key("stoppedTitle"), { defaultValue: "The backend is stopped." }),
    unresponsive: notAnswering,
    external: notAnswering,
  }[kind];
  const detail = {
    restarting: tCommon(key("detail"), {
      defaultValue: "What you see may be out of date and actions will fail until it is back. The app reconnects by itself.",
    }),
    gaveUp: tCommon(key("gaveUpDetail"), {
      defaultValue: "The app stopped trying to start it by itself. Restart it to try again.",
    }),
    stopped: tCommon(key("stoppedDetail"), {
      defaultValue: "Nothing starts it again by itself. Restart it to continue.",
    }),
    unresponsive: tCommon(key("unresponsiveDetail"), {
      defaultValue: "It is still running and may be busy. The app reconnects once it answers. Restart it if this goes on.",
    }),
    external: tCommon(key("waitingDetail"), {
      defaultValue: "What you see may be out of date and actions will fail until it is back. The app reconnects once it answers again.",
    }),
  }[kind];
  const recentExits = info?.recentExits ?? 0;
  const reason = kind === "gaveUp" ? info?.restartReason?.trim() : null;
  return (
    <div className={`notice-banner warn-banner backend-offline-banner backend-offline-${kind}`} role="status">
      <strong>{title}</strong>{" "}
      <span>{detail}</span>
      {kind === "gaveUp" && recentExits > 0 ? (
        <span>
          {tCommon(key("recentExits"), {
            count: recentExits,
            defaultValue: "It stopped {count, plural, one {# time} other {# times}} in the last minute.",
          })}
        </span>
      ) : null}
      {canRestartBackend(kind) && onRestart ? (
        <button className="secondary-button backend-offline-restart" type="button" disabled={busy} onClick={onRestart}>
          {tCommon(key("restart"), { defaultValue: "Restart backend" })}
        </button>
      ) : null}
      {reason ? (
        <div className="backend-offline-reason">
          <span>{tCommon(key("reason"), { defaultValue: "Why it stopped:" })}</span>
          <pre className="mono-text">{reason}</pre>
          {info?.logPath ? (
            <span className="mono-text">{tCommon(key("logPath"), { path: info.logPath, defaultValue: "Full log: {path}" })}</span>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
