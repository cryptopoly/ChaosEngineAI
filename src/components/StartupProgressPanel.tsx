import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { invoke, isTauri } from "@tauri-apps/api/core";
import type { TauriBackendInfo } from "../types";
import { CopyButton } from "./CopyButton";

interface Props {
  elapsedSeconds: number;
  backendOnline: boolean;
  tauriBackend: TauriBackendInfo | null;
}

// First launch of a packaged ChaosEngineAI build does three heavy things
// before the UI has anything to render:
//
//   1. Tauri extracts the bundled ~280 MB runtime tarball into a
//      manifest-hash-suffixed cache dir. Cold SSD + gunzip = 5-15 s.
//   2. The Rust shell spawns the Python sidecar. Python 3.11 imports
//      the core FastAPI app. Heavier image/video/cache runtimes stay lazy
//      until their routes are used.
//   3. The FastAPI server finishes binding its port and answers
//      /api/workspace, which releases the splash.
//
// Subsequent launches (runtime already extracted, Python modules in
// the OS page cache) are 2-5 s end to end. Showing a static
// "Loading workspace state..." for 30 s on first launch made the app
// feel hung. This panel says one plain thing for all of it, with the phase
// in small print, driven off elapsed wall time + the tauri-side backend info.
// The shell keeps a message in ``startupError`` for two different things. Once
// the sidecar process is gone it is a failure. While the process still runs it
// is a note (a slow start, a port fallback) and the splash keeps waiting.
export function startupFailure(info: TauriBackendInfo | null): string | null {
  const message = info?.startupError;
  return message && !info?.processRunning ? message : null;
}

export function startupNote(info: TauriBackendInfo | null): string | null {
  const message = info?.startupError;
  return message && info?.processRunning ? message : null;
}

export function StartupProgressPanel(props: Props) {
  const { t } = useTranslation("common");
  const { backendOnline, tauriBackend } = props;
  const [tries, setTries] = useState(0);
  const [startedAt, setStartedAt] = useState(0);
  const [starting, setStarting] = useState(false);
  const elapsedSeconds = props.elapsedSeconds - startedAt;
  const failure = startupFailure(tauriBackend);
  const note = startupNote(tauriBackend);
  const logPath = tauriBackend?.logPath;
  const logLine = logPath
    ? t("startupProgress.logPath", { defaultValue: "Backend log: {path}", path: logPath })
    : null;

  // The page keeps asking the shell (useWorkspace) and so sees how it went.
  async function tryAgain() {
    setStarting(true);
    setStartedAt(props.elapsedSeconds);
    await invoke("restart_backend_sidecar").catch(() => undefined);
    setTries((count) => count + 1);
    setStarting(false);
  }

  if (failure) {
    return (
      <div className="loading-state loading-state-error">
        <div className="loading-state-title" role="alert">
          {t("startupProgress.failed.title", { defaultValue: "ChaosEngineAI could not start" })}
        </div>
        <div className="loading-state-detail">
          {tries === 0
            ? t("startupProgress.failed.hint", { defaultValue: "Press Try again first. What went wrong is written below." })
            : t("startupProgress.failed.again", {
                defaultValue: "It still does not start. Restart the computer. If that does not help, install the app again over this one: your chats, projects and models stay.",
              })}
        </div>
        <div className="loading-state-detail loading-state-log">{failure}</div>
        <div className="loading-state-actions">
          <button className="primary-button" type="button" disabled={starting} onClick={() => void tryAgain()}>
            {starting
              ? t("startupProgress.failed.starting", { defaultValue: "Starting…" })
              : t("actions.tryAgain", { defaultValue: "Try again" })}
          </button>
          <CopyButton
            text={[failure, logLine].filter(Boolean).join("\n\n")}
            label={t("startupProgress.failed.copy", { defaultValue: "Copy details" })}
          />
          {logPath ? (
            <button className="secondary-button" type="button" onClick={() => void showLog(logPath)}>
              {t("startupProgress.failed.showLog", { defaultValue: "Show log file" })}
            </button>
          ) : null}
        </div>
        {logLine ? <div className="loading-state-elapsed">{logLine}</div> : null}
      </div>
    );
  }

  const slow = elapsedSeconds > 45;
  const waitsForOthers = !backendOnline && !isTauri();
  return (
    <div className="loading-state loading-state-progress">
      <div className="loading-state-spinner" aria-hidden="true" />
      <div className="loading-state-title">
        {waitsForOthers
          ? t("startupProgress.phase.browserWaiting.title", { defaultValue: "Waiting for the backend" })
          : t("startupProgress.title", { defaultValue: "Getting ready" })}
      </div>
      <div className="loading-state-detail">
        {waitsForOthers
          ? t("startupProgress.phase.browserWaiting.detail", {
              defaultValue: "No backend answers yet. Start the app or its backend; this page loads by itself once it answers.",
            })
          : slow
            ? t("startupProgress.slow", {
                defaultValue: "This takes longer than usual. If it does not end within two more minutes, close the app and open it again.",
              })
            : t("startupProgress.detail", { defaultValue: "The first start, and the first one after an update, can take a minute." })}
      </div>
      <div className="loading-state-elapsed">
        {[
          waitsForOthers ? null : pickPhase(t, elapsedSeconds, backendOnline, tauriBackend),
          t("startupProgress.elapsed", { defaultValue: "{seconds}s elapsed", seconds: elapsedSeconds }),
        ].filter(Boolean).join(" · ")}
      </div>
      {note ? <div className="loading-state-elapsed">{note}</div> : null}
      {logLine && slow ? <div className="loading-state-elapsed">{logLine}</div> : null}
    </div>
  );
}

async function showLog(path: string): Promise<void> {
  const { revealItemInDir } = await import("@tauri-apps/plugin-opener");
  await revealItemInDir(path).catch(() => undefined); // its path is on the page
}

/** What the desktop app is doing, for the small print: the shell says only whether the sidecar runs. */
function pickPhase(
  t: TFunction,
  elapsedSeconds: number,
  backendOnline: boolean,
  tauriBackend: TauriBackendInfo | null,
): string {
  // Backend is up; we're just waiting on the workspace payload. Usually
  // a fraction of a second — only visible when getWorkspace does heavy
  // work on a fresh install (catalog scan, disk probe).
  if (backendOnline) {
    return t("startupProgress.phase.loadingWorkspace.title", { defaultValue: "Loading workspace state" });
  }

  // The Rust shell exposes `started=true` once the sidecar process has
  // been spawned. Before that we're in extraction / boot territory.
  const sidecarSpawned = tauriBackend?.started === true;

  if (!sidecarSpawned && elapsedSeconds < 4) {
    return t("startupProgress.phase.startingSidecar.title", { defaultValue: "Starting backend sidecar" });
  }
  if (!sidecarSpawned && elapsedSeconds < 15) {
    return t("startupProgress.phase.extractingRuntime.title", { defaultValue: "Preparing runtime" });
  }
  if (elapsedSeconds < 25) {
    return t("startupProgress.phase.startingPython.title", { defaultValue: "Starting Python runtime" });
  }
  return t("startupProgress.phase.waitingBackend.title", { defaultValue: "Waiting for backend" });
}
