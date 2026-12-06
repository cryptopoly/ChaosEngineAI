import type { TauriBackendInfo } from "../types";

/**
 * What the backend-offline banner says (B1410). Only `restarting` may promise that the app reconnects by
 * itself: the shell starts a sidecar it spawned again after it died, a few times a minute at most.
 *
 * - `restarting`: the shell is about to start, or is starting, the sidecar again.
 * - `gaveUp`: it died too often (or could not be started again); only Restart brings it back.
 * - `stopped`: the sidecar this app started is not running and nothing will start it (the user's Stop).
 * - `unresponsive`: the sidecar runs but does not answer (busy or hung).
 * - `external`: a backend this app did not start (attached, a build-time API base, or a browser page);
 *   the app can only wait for it to answer again.
 */
export type BackendOfflineKind = "restarting" | "gaveUp" | "stopped" | "unresponsive" | "external";

/** True when the app owns the backend process and may stop or start it. */
function ownsBackend(info: TauriBackendInfo | null | undefined, apiBaseOverride: boolean): info is TauriBackendInfo {
  return Boolean(info && !apiBaseOverride && info.managedByTauri && info.launcherMode !== "attached");
}

export function backendOfflineKind(
  info: TauriBackendInfo | null | undefined,
  apiBaseOverride: boolean,
): BackendOfflineKind {
  if (!ownsBackend(info, apiBaseOverride)) return "external";
  if (info.restartState === "scheduled" || info.restartState === "restarting") return "restarting";
  if (info.restartState === "gaveUp") return "gaveUp";
  return info.processRunning ? "unresponsive" : "stopped";
}

/** Restart is offered only for a backend this app started, and not while the shell is restarting it. */
export function canRestartBackend(kind: BackendOfflineKind): boolean {
  return kind === "gaveUp" || kind === "stopped" || kind === "unresponsive";
}

/**
 * True when the shell already knows its sidecar is down (exited, being started again, or given up), so the
 * window can skip asking the backend: on Windows a request to a port nobody listens on takes about 2 s to fail.
 * A running sidecar is always asked, so a slow probe in the shell never marks a live backend offline.
 */
export function shellReportsBackendDown(info: TauriBackendInfo | null | undefined): boolean {
  if (!ownsBackend(info, false)) return false;
  if (info.restartState && info.restartState !== "idle") return true;
  return info.processRunning === false;
}
