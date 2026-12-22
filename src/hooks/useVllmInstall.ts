import { useCallback, useEffect } from "react";

import { getVllmInstallStatus, getVllmStatus, startVllmInstall, type VllmJobState, type VllmStatus } from "../api";
import { useInstallJob } from "./useInstallJob";

const VLLM = {
  start: () => startVllmInstall(),
  readJob: () => getVllmInstallStatus(),
  readStatus: () => getVllmStatus(),
  showFinished: true,
};

export interface UseVllmInstallReturn {
  status: VllmStatus | null;
  job: VllmJobState | null;
  error: string | null;
  running: boolean;
  install: () => Promise<void>;
}

/** vLLM's own environment on Linux: what is installed, and the background job that installs it. */
export function useVllmInstall(backendOnline: boolean): UseVllmInstallReturn {
  const { job, status, installing, error, install: start, refresh } = useInstallJob(VLLM);

  // Reads again when the backend is back; an install started elsewhere (the Boost Pack row, the launch dialog) is
  // picked up here.
  useEffect(() => {
    if (backendOnline) void refresh();
  }, [backendOnline, refresh]);

  // The panel shows `error`; nothing is left to catch.
  const install = useCallback(() => start().catch(() => undefined), [start]);

  return { status, job, error, running: installing, install };
}
