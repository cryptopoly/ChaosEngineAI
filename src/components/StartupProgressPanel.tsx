import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { isTauri } from "@tauri-apps/api/core";
import type { TauriBackendInfo } from "../types";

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
// feel hung. This panel turns the wait into a phased narrative driven
// off elapsed wall time + the tauri-side backend info.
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
  const { elapsedSeconds, backendOnline, tauriBackend } = props;
  const failure = startupFailure(tauriBackend);
  const note = startupNote(tauriBackend);
  const logPath = tauriBackend?.logPath;
  const logLine = logPath
    ? t("startupProgress.logPath", { defaultValue: "Backend log: {path}", path: logPath })
    : null;

  if (failure) {
    return (
      <div className="loading-state loading-state-error">
        <div className="loading-state-title">
          {t("startupProgress.error.title", { defaultValue: "Backend failed to start" })}
        </div>
        <div className="loading-state-detail loading-state-log">{failure}</div>
        {logLine ? <div className="loading-state-elapsed">{logLine}</div> : null}
      </div>
    );
  }

  const phase = pickPhase(t, elapsedSeconds, backendOnline, tauriBackend);
  return (
    <div className="loading-state loading-state-progress">
      <div className="loading-state-spinner" aria-hidden="true" />
      <div className="loading-state-title">{phase.title}</div>
      <div className="loading-state-detail">{phase.detail}</div>
      {note ? <div className="loading-state-detail loading-state-log">{note}</div> : null}
      <div className="loading-state-elapsed">
        {elapsedSeconds > 45
          ? t("startupProgress.elapsedSlow", {
              defaultValue: "{seconds}s elapsed — first launches can take up to a minute",
              seconds: elapsedSeconds,
            })
          : t("startupProgress.elapsed", {
              defaultValue: "{seconds}s elapsed",
              seconds: elapsedSeconds,
            })}
      </div>
      {logLine && elapsedSeconds > 45 ? <div className="loading-state-elapsed">{logLine}</div> : null}
    </div>
  );
}

export function pickPhase(
  t: TFunction,
  elapsedSeconds: number,
  backendOnline: boolean,
  tauriBackend: TauriBackendInfo | null,
  inDesktopShell: boolean = isTauri(),
): { title: string; detail: string } {
  // Backend is up; we're just waiting on the workspace payload. Usually
  // a fraction of a second — only visible when getWorkspace does heavy
  // work on a fresh install (catalog scan, disk probe).
  if (backendOnline) {
    return {
      title: t("startupProgress.phase.loadingWorkspace.title", { defaultValue: "Loading workspace state" }),
      detail: t("startupProgress.phase.loadingWorkspace.detail", {
        defaultValue: "Backend is up — fetching your models, sessions, and settings.",
      }),
    };
  }

  // In a browser there is no shell: nothing is unpacked or started here, the page only waits for a backend
  // someone else runs. The desktop phases below would describe work that is not happening.
  if (!inDesktopShell) {
    return {
      title: t("startupProgress.phase.browserWaiting.title", { defaultValue: "Waiting for the backend" }),
      detail: t("startupProgress.phase.browserWaiting.detail", {
        defaultValue: "No backend answers yet. Start the app or its backend; this page loads by itself once it answers.",
      }),
    };
  }

  // The Rust shell exposes `started=true` once the sidecar process has
  // been spawned. Before that we're in extraction / boot territory.
  const sidecarSpawned = tauriBackend?.started === true;

  if (!sidecarSpawned && elapsedSeconds < 4) {
    return {
      title: t("startupProgress.phase.startingSidecar.title", { defaultValue: "Starting backend sidecar" }),
      detail: t("startupProgress.phase.startingSidecar.detail", {
        defaultValue: "Launching the ChaosEngineAI runtime.",
      }),
    };
  }
  if (!sidecarSpawned && elapsedSeconds < 15) {
    return {
      title: t("startupProgress.phase.extractingRuntime.title", { defaultValue: "Preparing runtime" }),
      detail: t("startupProgress.phase.extractingRuntime.detail", {
        defaultValue:
          "Locating the bundled Python runtime and llama.cpp. After an update this can include unpacking them once.",
      }),
    };
  }
  if (elapsedSeconds < 25) {
    return {
      title: t("startupProgress.phase.startingPython.title", { defaultValue: "Starting Python runtime" }),
      detail: t("startupProgress.phase.startingPython.detail", {
        defaultValue: "Loading the core API and restoring workspace state.",
      }),
    };
  }
  if (elapsedSeconds < 45) {
    return {
      title: t("startupProgress.phase.waitingBackend.title", { defaultValue: "Waiting for backend" }),
      detail: t("startupProgress.phase.waitingBackend.detail", {
        defaultValue:
          "The sidecar is still binding its API port and checking local runtime state.",
      }),
    };
  }
  return {
    title: t("startupProgress.phase.stillLoading.title", { defaultValue: "Still loading" }),
    detail: t("startupProgress.phase.stillLoading.detail", {
      defaultValue:
        "Cold-start imports are taking longer than usual. If this stalls for more than two minutes, quit and reopen — a stale manifest can force a re-extract.",
    }),
  };
}
