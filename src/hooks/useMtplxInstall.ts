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

export function useMtplxInstall(): UseMtplxInstallReturn {
  const { job, status, installing, error, install, refresh } = useInstallJob(MTPLX);
  return {
    mtplxJob: error ? notStartedJob(error) : job,
    mtplxStatus: status,
    installingMtplx: installing,
    handleInstallMtplx: install,
    refreshMtplxStatus: refresh,
  };
}
