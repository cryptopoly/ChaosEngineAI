import {
  getLtx2InstallStatus,
  getLtx2Status,
  startLtx2Install,
  type Ltx2JobState,
  type Ltx2Status,
} from "../api";
import { notStartedJob, useInstallJob } from "./useInstallJob";

const LTX2 = {
  start: () => startLtx2Install(),
  readJob: () => getLtx2InstallStatus(),
  readStatus: () => getLtx2Status(),
};

export interface UseLtx2InstallReturn {
  ltx2Job: Ltx2JobState | null;
  ltx2Status: Ltx2Status | null;
  installingLtx2: boolean;
  handleInstallLtx2: () => Promise<void>;
  refreshLtx2Status: () => Promise<void>;
}

/**
 * Install flow for the LTX-2.3 MLX video engine (ltx-2-mlx): POST starts the background
 * job, the hook follows it, and `onInstalled` runs once it finishes.
 */
export function useLtx2Install(onInstalled?: () => void | Promise<void>): UseLtx2InstallReturn {
  const { job, status, installing, error, install, refresh } = useInstallJob(LTX2, onInstalled);
  return {
    ltx2Job: error ? notStartedJob(error) : job,
    ltx2Status: status,
    installingLtx2: installing,
    handleInstallLtx2: install,
    refreshLtx2Status: refresh,
  };
}
