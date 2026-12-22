import { useCallback, useEffect } from "react";

import {
  getLlamaCudaInstallStatus,
  getLlamaCudaStatus,
  startLlamaCudaInstall,
  type LlamaCudaJobState,
  type LlamaCudaStatus,
} from "../api";
import { useInstallJob } from "./useInstallJob";

const LLAMA_CUDA = {
  start: () => startLlamaCudaInstall(),
  readJob: () => getLlamaCudaInstallStatus(),
  readStatus: () => getLlamaCudaStatus(),
};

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
  const { job, status, installing, error, install: start, refresh } = useInstallJob(LLAMA_CUDA);

  useEffect(() => {
    if (active) void refresh();
  }, [active, refresh]);

  // The panels show `error`; nothing is left to catch.
  const install = useCallback(() => start().catch(() => undefined), [start]);

  return { status, job, error, running: installing, install };
}
