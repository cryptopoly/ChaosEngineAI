import { useEffect, useRef, useState } from "react";
import {
  checkBackend,
  getWorkspace,
  getTauriBackendInfo,
} from "../api";
import { checkForUpdates } from "../updater";
import { emptyWorkspace } from "../defaults";
import { settingsDraftFromWorkspace } from "../utils";
import type { TauriBackendInfo, WorkspaceData } from "../types";

/** Words in the backend's notes about an outdated llama-server (llama_cpp_engine.py); such an error stays up. */
export const LLAMA_SERVER_TOO_OLD = "needs a newer llama-server";

function shouldKeepLocalOnlySession(session: WorkspaceData["chatSessions"][number]) {
  if (session.id.startsWith("draft-")) return true;
  if (session.messages.length > 0) return true;
  return Boolean(session.documents && session.documents.length > 0);
}

export function useWorkspace() {
  const [workspace, setWorkspace] = useState<WorkspaceData>(emptyWorkspace);
  const [loading, setLoading] = useState(true);
  // Elapsed seconds since the initial load started. Drives a phased
  // startup message in App.tsx so users on first-launch cold starts
  // (extract 280 MB runtime, spawn Python, import FastAPI/MLX) can
  // see *what* is taking the time instead of staring at a static
  // "Loading workspace state..." for 30 s.
  const [loadingElapsedSeconds, setLoadingElapsedSeconds] = useState(0);
  const [backendOnline, setBackendOnline] = useState(false);
  const [tauriBackend, setTauriBackend] = useState<TauriBackendInfo | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const busy = busyAction !== null;

  const [error, setErrorState] = useState<string | null>(null);
  const errorTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  function setError(msg: string | null) {
    if (errorTimerRef.current) clearTimeout(errorTimerRef.current);
    setErrorState(msg);
    const isSticky = !!msg && msg.includes(LLAMA_SERVER_TOO_OLD);
    if (msg && !isSticky) {
      errorTimerRef.current = setTimeout(() => setErrorState(null), 8000);
    }
  }

  const [rebuildingLlama, setRebuildingLlama] = useState(false);
  const [rebuildOutput, setRebuildOutput] = useState<string | null>(null);

  async function handleRebuildLlamaCpp() {
    setRebuildingLlama(true);
    setRebuildOutput(null);
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const result = await invoke<{ ok: boolean; exitCode: number | null; output: string }>(
        "rebuild_llama_cpp",
      );
      setRebuildOutput(result.output);
      if (result.ok) {
        setError(null);
        try {
          await invoke("restart_backend_sidecar");
        } catch {
          /* best-effort restart */
        }
      } else {
        setError(`Rebuild failed (exit ${result.exitCode ?? "?"}). See output below.`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Rebuild failed to start.");
    } finally {
      setRebuildingLlama(false);
    }
  }

  function applyWorkspacePayload(payload: WorkspaceData) {
    setWorkspace((current) => {
      const currentSessionMap = new Map(current.chatSessions.map((s) => [s.id, s]));
      const mergedSessions = payload.chatSessions.map((backendSession) => {
        const local = currentSessionMap.get(backendSession.id);
        if (local && local.messages.length > backendSession.messages.length) {
          return local;
        }
        return backendSession;
      });
      const backendIds = new Set(payload.chatSessions.map((s) => s.id));
      for (const local of current.chatSessions) {
        if (!backendIds.has(local.id) && shouldKeepLocalOnlySession(local)) {
          mergedSessions.push(local);
        }
      }
      return { ...payload, chatSessions: mergedSessions };
    });
  }

  async function refreshWorkspace(preferredChatId?: string) {
    const online = await checkBackend();
    if (!online) {
      try {
        const payload = await getWorkspace();
        setBackendOnline(true);
        applyWorkspacePayload(payload);
        return { online: true, payload, preferredChatId };
      } catch {
        setBackendOnline(false);
        return { online: false, payload: null, preferredChatId };
      }
    }
    setBackendOnline(true);
    const payload = await getWorkspace();
    // Merge chat sessions rather than replacing wholesale — this prevents
    // in-flight streaming messages from vanishing when a background poll
    // returns stale session data from the backend.
    applyWorkspacePayload(payload);
    return { online, payload, preferredChatId };
  }

  // Background update check on startup
  useEffect(() => {
    const timer = setTimeout(() => {
      void checkForUpdates({ silent: true });
    }, 4000);
    return () => clearTimeout(timer);
  }, []);

  // The backend answers the first workspace request while its library scan is
  // still running (a few seconds to a minute on a big model folder) with an
  // empty list and ``libraryStatus: "scanning"``. Nothing refetched afterwards,
  // so a window opened right after launch showed "No models found" until the
  // user reloaded it. Poll until the scan finishes.
  useEffect(() => {
    if (workspace.libraryStatus !== "scanning") return undefined;
    const timer = setInterval(() => {
      void refreshWorkspace().catch(() => undefined);
    }, 2000);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workspace.libraryStatus]);

  // Initial workspace load — retry until the backend is ready.
  //
  // The Tauri sidecar now bootstraps on a background thread so the window
  // paints instantly, which means the backend may not be ready for anywhere
  // from ~2s (warm start) to ~30s (cold first launch: extract embedded
  // runtime, start Python, import FastAPI/MLX). A fixed retry budget gave
  // up before cold starts finished and left the workspace stuck empty with
  // nothing to retrigger the load. Instead, keep trying until we succeed or
  // the component unmounts. The wait between tries stays at a second at most:
  // a try against a backend that is not up yet fails at once on localhost,
  // and the 10 s cap used before let a backend that was ready at 11 s wait
  // until about 17 s for the next try.
  useEffect(() => {
    let cancelled = false;
    const startedAt = Date.now();
    // Tick once per second so App.tsx can render a phased startup
    // message ("Extracting runtime", "Starting Python", ...) driven
    // off elapsed wall time rather than a silent spinner.
    const elapsedTimer = setInterval(() => {
      if (!cancelled) {
        setLoadingElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
      }
    }, 1000);

    async function loadInitial(): Promise<void> {
      let attempt = 0;
      while (!cancelled) {
        // In the desktop app the shell knows when the sidecar first answers. Until it
        // says so, ask the shell again (an IPC call returns at once) instead of the
        // backend: Windows takes about 2 s to refuse each request to a port nobody
        // listens on yet, so a try made while the backend started held up the next
        // one by about 4 s, and the window showed a ready backend about 5 s late.
        // (Not keyed on managedByTauri: the shell sets that only after its launch
        // checks, so the first replies still say false.)
        const shellInfo = await getTauriBackendInfo(true);
        if (cancelled) return;
        if (
          shellInfo
          && !shellInfo.started
          && !shellInfo.startupError
          && !import.meta.env.VITE_CHAOSENGINE_API_BASE
        ) {
          setTauriBackend(shellInfo);
          await new Promise((r) => setTimeout(r, 250));
          continue;
        }
        if (attempt > 0) {
          const delay = Math.min(1_000, 400 * Math.pow(1.6, attempt - 1));
          await new Promise((r) => setTimeout(r, delay));
        }
        attempt++;
        if (cancelled) return;
        try {
          const [healthOnline, payload, runtimeInfo] = await Promise.all([
            checkBackend(),
            getWorkspace(),
            getTauriBackendInfo(true),
          ]);
          if (cancelled) return;
          setBackendOnline(healthOnline || Boolean(payload));
          setTauriBackend(runtimeInfo);
          setWorkspace(payload);
          setLoading(false);
          // The elapsed-seconds ticker only feeds the startup splash. Left running it
          // re-rendered the whole app once a second for as long as it stayed open.
          clearInterval(elapsedTimer);
          return;
        } catch {
          if (!cancelled) {
            setBackendOnline(false);
            // Poll tauri backend info even while the FastAPI sidecar
            // is still booting — it's served by the Rust shell so it
            // comes online ~immediately and exposes startupError when
            // the sidecar fails to spawn at all. ``force`` matters: the
            // first reply is cached, and without a fresh read the splash
            // never learns that the sidecar died.
            try {
              const runtimeInfo = await getTauriBackendInfo(true);
              if (!cancelled) setTauriBackend(runtimeInfo);
            } catch {
              /* tauri command not ready yet */
            }
          }
        }
      }
    }

    void loadInitial();
    return () => {
      cancelled = true;
      clearInterval(elapsedTimer);
    };
  }, []);

  return {
    workspace,
    setWorkspace,
    loading,
    loadingElapsedSeconds,
    setLoading,
    backendOnline,
    setBackendOnline,
    tauriBackend,
    setTauriBackend,
    error,
    setError,
    busyAction,
    setBusyAction,
    busy,
    rebuildingLlama,
    rebuildOutput,
    setRebuildOutput,
    handleRebuildLlamaCpp,
    refreshWorkspace,
  };
}
