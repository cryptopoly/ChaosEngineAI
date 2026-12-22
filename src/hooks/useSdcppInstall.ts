import { useCallback, useEffect, useState } from "react";

import { cancelSdcppInstall, getSdcppStatus, removeSdcpp, startSdcppInstall, type SdcppStatus } from "../api/sdcpp";

const POLL_INTERVAL_MS = 1000;

export interface UseSdcppInstallReturn {
  /** Null until the backend has answered. */
  status: SdcppStatus | null;
  /** A request that failed before any job could say why. */
  requestError: string | null;
  busy: boolean;
  install: () => void;
  cancel: () => void;
  remove: () => void;
}

/** stable-diffusion.cpp's status and install job; asks again only while an install runs, whoever started it. */
export function useSdcppInstall(backendOnline: boolean): UseSdcppInstallReturn {
  const [status, setStatus] = useState<SdcppStatus | null>(null);
  const [requestError, setRequestError] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const running = status?.job.running ?? false;

  useEffect(() => {
    if (!backendOnline) return;
    let current = true;
    const read = () => {
      getSdcppStatus().then((next) => { if (current) setStatus(next); }).catch(() => undefined);
    };
    if (!running) {
      read();
      return () => { current = false; };
    }
    const timer = window.setInterval(read, POLL_INTERVAL_MS);
    return () => { current = false; window.clearInterval(timer); };
  }, [backendOnline, running]);

  const ask = useCallback((request: () => Promise<SdcppStatus>) => {
    setAsking(true);
    setRequestError(null);
    request()
      .then(setStatus)
      .catch((err: unknown) => setRequestError(err instanceof Error ? err.message : String(err)))
      .finally(() => setAsking(false));
  }, []);

  return {
    status, requestError, busy: asking,
    install: useCallback(() => ask(startSdcppInstall), [ask]),
    cancel: useCallback(() => ask(cancelSdcppInstall), [ask]),
    remove: useCallback(() => ask(removeSdcpp), [ask]),
  };
}
