import i18next from "i18next";
import { isRequestTimeout } from "../api/requestErrors";
import type { AppSettings, RuntimeStatus, TauriBackendInfo, WorkspaceData } from "../types";
import type { SettingsDraft } from "../types/chat";

export function serverOriginFromBase(baseUrl: string) {
  return baseUrl.replace(/\/v1\/?$/, "");
}

// Background refreshes can fire before the Tauri sidecar has bound its
// port (cold start on Windows is especially slow: extract embedded
// runtime, spawn Python, import FastAPI + torch). A transient fetch
// failure in that window is not a user-facing error — callers should
// swallow it and rely on the next poll/interaction to recover.
export function isTransientNetworkError(err: unknown): boolean {
  if (err instanceof TypeError) {
    // Browser-level fetch failures ("Failed to fetch", "Network request
    // failed", "NetworkError when attempting to fetch resource", etc.)
    // all surface as TypeError.
    return true;
  }
  if (isRequestTimeout(err)) return true;
  if (err instanceof Error) {
    const msg = err.message.toLowerCase();
    if (msg.includes("failed to fetch")) return true;
    if (msg.includes("timed out after")) return true;
    if (msg.includes("networkerror")) return true;
    if (msg.includes("load failed")) return true; // Safari
  }
  return false;
}

export function serverBaseFromOrigin(origin: string) {
  return `${origin.replace(/\/$/, "")}/v1`;
}

export function syncRuntime(current: WorkspaceData, runtime: RuntimeStatus): WorkspaceData {
  return {
    ...current,
    runtime,
    server: {
      ...current.server,
      status: runtime.serverReady ? "running" : "idle",
      activeConnections: runtime.activeRequests,
      concurrentRequests: runtime.activeRequests,
      requestsServed: runtime.requestsServed,
      loadedModelName: runtime.loadedModel?.name ?? null,
      loading: runtime.loadedModel ? null : current.server.loading,
    },
  };
}

export function syncStoppedBackend(current: WorkspaceData, runtimeInfo: TauriBackendInfo | null): WorkspaceData {
  const origin = runtimeInfo?.apiBase ?? serverOriginFromBase(current.server.localhostUrl ?? current.server.baseUrl);
  const localhostUrl = serverBaseFromOrigin(origin);
  return {
    ...current,
    runtime: {
      ...current.runtime,
      state: "idle",
      loadedModel: null,
      supportsGeneration: false,
      serverReady: false,
      activeRequests: 0,
      runtimeNote: i18next.t("runtime:stopped.note", { defaultValue: "The local API service is stopped." }),
    },
    server: {
      ...current.server,
      status: "idle",
      baseUrl: localhostUrl,
      localhostUrl,
      activeConnections: 0,
      concurrentRequests: 0,
      loadedModelName: null,
      loading: null,
      remoteAccessActive: false,
      logTail: [
        i18next.t("runtime:stopped.log", { defaultValue: "API service stopped." }),
        i18next.t("runtime:stopped.hint", { defaultValue: "Use Restart to bring the local API back online." }),
        ...(runtimeInfo?.startupError ? [runtimeInfo.startupError] : []),
      ].slice(0, 3),
    },
  };
}

export function settingsDraftFromWorkspace(settings: AppSettings): SettingsDraft {
  // FU-042: ``"system"`` is the sentinel for "auto-detect at runtime"
  // — we hand it through unchanged so the dropdown defaults to it for
  // fresh installs.  Unknown explicit locales fall back to ``"en"`` in
  // the i18n layer; the draft itself preserves whatever the user picked.
  const clockRaw = settings?.clockFormat;
  const clockFormat: SettingsDraft["clockFormat"] =
    clockRaw === "12h" || clockRaw === "24h" || clockRaw === "system" ? clockRaw : "system";
  return {
    modelDirectories: settings?.modelDirectories ?? [],
    preferredServerPort: settings?.preferredServerPort ?? 8876,
    allowRemoteConnections: settings?.allowRemoteConnections ?? false,
    requireApiAuth: settings?.requireApiAuth ?? true,
    remoteProviders: settings?.remoteProviders ?? [],
    huggingFaceToken: "",
    hasHuggingFaceToken: settings?.hasHuggingFaceToken ?? false,
    huggingFaceTokenMasked: settings?.huggingFaceToken ?? "",
    dataDirectory: settings?.dataDirectory ?? "",
    imageOutputsDirectory: settings?.imageOutputsDirectory ?? "",
    videoOutputsDirectory: settings?.videoOutputsDirectory ?? "",
    locale: settings?.locale ?? "system",
    clockFormat,
  };
}
