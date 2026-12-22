import {
  getMtplxInstallStatus,
  getMtplxStatus,
  startMtplxInstall,
  type MtplxJobState,
  type MtplxStatus,
} from "../api";
import { notStartedJob, useInstallJob } from "./useInstallJob";

const MTPLX = {
  start: () => startMtplxInstall(),
  readJob: () => getMtplxInstallStatus(),
  readStatus: () => getMtplxStatus(),
};

export interface UseMtplxInstallReturn {
  mtplxJob: MtplxJobState | null;
  mtplxStatus: MtplxStatus | null;
  installingMtplx: boolean;
  handleInstallMtplx: () => Promise<void>;
  refreshMtplxStatus: () => Promise<void>;
}

/**
 * Install flow for the MTPLX engine: POST starts the background job, the hook follows it, and `onInstalled` runs once
 * it finishes, so the caller can re-read the system flags the launch settings gate on.
 */
export function useMtplxInstall(onInstalled?: () => void | Promise<void>): UseMtplxInstallReturn {
  const { job, status, installing, error, install, refresh } = useInstallJob(MTPLX, onInstalled);
  return {
    mtplxJob: error ? notStartedJob(error) : job,
    mtplxStatus: status,
    installingMtplx: installing,
    handleInstallMtplx: install,
    refreshMtplxStatus: refresh,
  };
}
