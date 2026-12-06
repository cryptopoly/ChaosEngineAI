import { useCallback, useEffect, useRef, useState } from "react";

import {
  getLlamaCudaInstallStatus,
  getLlamaCudaStatus,
  startLlamaCudaInstall,
  type LlamaCudaJobState,
  type LlamaCudaStatus,
} from "../api";

const POLL_INTERVAL_MS = 1500;

export interface UseLlamaCudaInstallReturn {
  status: LlamaCudaStatus | null;
  job: LlamaCudaJobState | null;
  error: string | null;
  running: boolean;
  install: () => Promise<void>;
}

/**
 * Status and install flow for the CUDA llama-server, shared by the Diagnostics panel and the chat
 * launch dialog. Reads the status while `active`, and picks up an install already running in the
 * backend (started from the other place) so its progress shows here too.
 */
export function useLlamaCudaInstall(active: boolean): UseLlamaCudaInstallReturn {
  const [status, setStatus] = useState<LlamaCudaStatus | null>(null);
  const [job, setJob] = useState<LlamaCudaJobState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  const stopPoll = useCallback(() => {
    if (timer.current !== null) window.clearInterval(timer.current);
    timer.current = null;
  }, []);

  const refresh = useCallback(async () => {
    try {
      setStatus(await getLlamaCudaStatus());
    } catch {
      setStatus(null);
    }
  }, []);

  const poll = useCallback(() => {
    stopPoll();
    timer.current = window.setInterval(async () => {
      try {
        const next = await getLlamaCudaInstallStatus();
        setJob(next);
        if (next.done) {
          stopPoll();
          await refresh();
        }
      } catch (err) {
        stopPoll();
        setError(err instanceof Error ? err.message : String(err));
      }
    }, POLL_INTERVAL_MS);
  }, [refresh, stopPoll]);

  useEffect(() => {
    if (!active) return undefined;
    void refresh();
    void (async () => {
      try {
        const current = await getLlamaCudaInstallStatus();
        if (!current.done && current.phase !== "idle") {
          setJob(current);
          poll();
        }
      } catch {
        // No job to pick up.
      }
    })();
    return stopPoll;
  }, [active, refresh, poll, stopPoll]);

  const install = useCallback(async () => {
    setError(null);
    try {
      setJob(await startLlamaCudaInstall());
      poll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [poll]);

  return { status, job, error, running: job !== null && !job.done, install };
}
