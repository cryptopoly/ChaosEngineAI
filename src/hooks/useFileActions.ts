import i18next from "i18next";
import { openHtmlChallengeFile, openMediaFile, revealModelPath } from "../api";
import { useOwnError } from "./useOwnError";


function fileUrlFromPath(path: string): string {
  if (/^(https?|file):\/\//i.test(path)) return path;
  const normalized = path.replace(/\\/g, "/");
  const encoded = normalized.split("/").map((part) => encodeURIComponent(part)).join("/");
  return `${normalized.startsWith("/") ? "file://" : "file:///"}${encoded}`;
}


/**
 * Cross-platform file / URL action handlers used across the My Models /
 * library / chat / images / video tabs. Each handler tries the backend
 * first when it's online (so reveal-in-finder uses the same persisted
 * path resolution as the rest of the app) and falls back to Tauri's
 * opener plugin when the backend is unreachable.
 *
 * Extracted from ``src/App.tsx`` as part of the v0.8.0 refactor.
 */
export function useFileActions(
  backendOnline: boolean,
  setError: (msg: string | null, only?: string) => void,
) {
  const tellError = useOwnError(setError);

  async function handleRevealPath(path: string) {
    tellError(null);
    try {
      if (backendOnline) {
        await revealModelPath(path);
        return;
      }
    } catch { /* fallback below */ }
    try {
      const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
      const parentDir = path.replace(/\/[^/]+$/, "");
      await tauriInvoke("plugin:opener|open_path", { path: parentDir });
    } catch {
      tellError(i18next.t("common:actionErrors.openFolder", { defaultValue: "Could not open file location. Try navigating manually to: {path}", path }));
    }
  }

  async function handleOpenFilePath(path: string) {
    tellError(null);
    if (backendOnline) {
      // Pictures, clips and sound the app made: the backend opens them in the system's default app.
      try {
        await openMediaFile(path);
        return;
      } catch { /* an HTML Challenge file, or the backend is not the one that made it */ }
      try {
        await openHtmlChallengeFile(path);
        return;
      } catch { /* fallback below */ }
    }
    try {
      const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
      await tauriInvoke("plugin:opener|open_url", { url: fileUrlFromPath(path) });
      return;
    } catch { /* fall through */ }
    try {
      const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
      await tauriInvoke("plugin:opener|open_path", { path });
    } catch {
      tellError(i18next.t("common:actionErrors.openFile", { defaultValue: "Could not open file. Try opening this path manually: {path}", path }));
    }
  }

  async function handleOpenExternalUrl(url: string) {
    tellError(null);
    if (/^(\/|[A-Za-z]:[\\/])/.test(url)) {
      await handleOpenFilePath(url);
      return;
    }
    try {
      const { invoke: tauriInvoke } = await import("@tauri-apps/api/core");
      await tauriInvoke("plugin:opener|open_url", { url });
      return;
    } catch { /* fall through */ }
    try {
      const opened = window.open(url, "_blank", "noopener,noreferrer");
      if (opened) return;
    } catch { /* fall through */ }
    tellError(i18next.t("common:actionErrors.openLink", { defaultValue: "Could not open link. Try opening this URL manually: {url}", url }));
  }

  return {
    handleRevealPath,
    handleOpenFilePath,
    handleOpenExternalUrl,
  };
}
