import {
  getMfluxInstallStatus,
  getMfluxStatus,
  startMfluxInstall,
  type MfluxJobState,
  type MfluxStatus,
} from "../api";
import { notStartedJob, useInstallJob } from "./useInstallJob";

const MFLUX = {
  start: () => startMfluxInstall(),
  readJob: () => getMfluxInstallStatus(),
  readStatus: () => getMfluxStatus(),
};

export interface UseMfluxInstallReturn {
  mfluxJob: MfluxJobState | null;
  mfluxStatus: MfluxStatus | null;
  installingMflux: boolean;
  handleInstallMflux: () => Promise<void>;
  refreshMfluxStatus: () => Promise<void>;
}

/**
 * Install flow for the mflux MLX image engine: POST starts the background
 * job, the hook follows it, and `onInstalled` runs once it finishes.
 */
export function useMfluxInstall(onInstalled?: () => void | Promise<void>): UseMfluxInstallReturn {
  const { job, status, installing, error, install, refresh } = useInstallJob(MFLUX, onInstalled);
  return {
    mfluxJob: error ? notStartedJob(error) : job,
    mfluxStatus: status,
    installingMflux: installing,
    handleInstallMflux: install,
    refreshMfluxStatus: refresh,
  };
}
