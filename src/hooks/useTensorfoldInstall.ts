import {
  getTensorfoldInstallStatus,
  getTensorfoldStatus,
  startTensorfoldInstall,
  type TensorfoldExtra,
  type TensorfoldJobState,
  type TensorfoldStatus,
} from "../api";
import { notStartedJob, useInstallJob } from "./useInstallJob";

const TENSORFOLD = {
  start: (extras?: TensorfoldExtra[]) => startTensorfoldInstall(extras),
  readJob: () => getTensorfoldInstallStatus(),
  readStatus: () => getTensorfoldStatus(),
};

export interface UseTensorfoldInstallReturn {
  tensorfoldJob: TensorfoldJobState | null;
  tensorfoldStatus: TensorfoldStatus | null;
  installingTensorfold: boolean;
  handleInstallTensorfold: (extras?: TensorfoldExtra[]) => Promise<void>;
  refreshTensorfoldStatus: () => Promise<void>;
}

/**
 * Install flow for the TensorFold engine: POST starts the background job,
 * the hook follows it, and `onInstalled` runs once it finishes so the caller
 * can re-read the capability flags the launch settings gate on. Passing
 * `extras` adds optional pieces (image input, structured output) to an
 * existing install instead of reinstalling it.
 */
export function useTensorfoldInstall(onInstalled?: () => void | Promise<void>): UseTensorfoldInstallReturn {
  const { job, status, installing, error, install, refresh } = useInstallJob(TENSORFOLD, onInstalled);
  return {
    tensorfoldJob: error ? notStartedJob(error) : job,
    tensorfoldStatus: status,
    installingTensorfold: installing,
    handleInstallTensorfold: install,
    refreshTensorfoldStatus: refresh,
  };
}
