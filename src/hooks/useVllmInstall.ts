import { useCallback, useEffect, useState } from "react";

import { getVllmInstallStatus, getVllmStatus, startVllmInstall, type VllmJobState, type VllmStatus } from "../api";

const POLL_INTERVAL_MS = 1500;

export interface UseVllmInstallReturn {
  status: VllmStatus | null;
  job: VllmJobState | null;
  error: string | null;
  running: boolean;
  install: () => Promise<void>;
}

/** vLLM's own environment on Linux: what is installed, and the background job that installs it. */
export function useVllmInstall(backendOnline: boolean): UseVllmInstallReturn {
  const [status, setStatus] = useState<VllmStatus | null>(null);
  const [job, setJob] = useState<VllmJobState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const polling = job != null && !job.done && job.phase !== "idle";

  const refresh = useCallback(async () => {
    try {
      setStatus(await getVllmStatus());
    } catch {
      // Nothing shows without a status; the rest of the tab reports a backend that does not answer.
    }
  }, []);

  useEffect(() => {
    if (!backendOnline) return;
    void refresh();
    // An install started elsewhere (the Boost Pack row, the launch dialog) is picked up here.
    getVllmInstallStatus().then(setJob).catch(() => undefined);
  }, [backendOnline, refresh]);

  useEffect(() => {
    if (!polling) return;
    const timer = window.setInterval(() => {
      getVllmInstallStatus()
        .then((next) => {
          setJob(next);
          if (next.done) void refresh();
        })
        .catch(() => undefined);
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [polling, refresh]);

  const install = useCallback(async () => {
    setStarting(true);
    setError(null);
    try {
      setJob(await startVllmInstall());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }, []);

  return { status, job, error, running: polling || starting, install };
}
