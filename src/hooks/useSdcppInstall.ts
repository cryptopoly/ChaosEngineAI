import { useEffect, useSyncExternalStore } from "react";

import { cancelSdcppInstall, getSdcppStatus, removeSdcpp, startSdcppInstall, type SdcppStatus } from "../api/sdcpp";

const POLL_INTERVAL_MS = 1000;

interface SdcppState {
  /** Null until the backend has answered. */
  status: SdcppStatus | null;
  /** A request that failed before any job could say why. */
  requestError: string | null;
  busy: boolean;
}

export interface UseSdcppInstallReturn extends SdcppState {
  install: () => void;
  cancel: () => void;
  remove: () => void;
}

// One status and one job for the whole app: the button is on several screens, and a model's Download starts it too.
let state: SdcppState = { status: null, requestError: null, busy: false };
let timer: ReturnType<typeof setInterval> | null = null;
// Goes up with every start, cancel and removal: a status that was asked for before is out of date when it arrives.
let asks = 0;
let programs = 0;
const listeners = new Set<() => void>();

const inUse = (status: SdcppStatus | null) => `${status?.source ?? null} ${status?.path ?? null}`;

function set(change: Partial<SdcppState>) {
  // The first answer counts too: the catalogues may be older than an install in another window.
  if (change.status && inUse(state.status) !== inUse(change.status)) programs += 1;
  state = { ...state, ...change };
  // Ask again only while an install runs, whoever started it.
  if (state.status?.job.running && timer === null) {
    timer = setInterval(read, POLL_INTERVAL_MS);
  } else if (!state.status?.job.running && timer !== null) {
    clearInterval(timer);
    timer = null;
  }
  for (const listener of listeners) listener();
}

function read() {
  const asked = asks;
  getSdcppStatus().then((status) => { if (asked === asks) set({ status }); }).catch(() => undefined);
}

async function ask(request: () => Promise<SdcppStatus>): Promise<void> {
  asks += 1;
  set({ busy: true, requestError: null });
  try {
    const status = await request();
    asks += 1;
    set({ status, busy: false });
  } catch (err) {
    set({ requestError: err instanceof Error ? err.message : String(err), busy: false });
    throw err;
  }
}

/** Start the install; one that runs already goes on. Rejects when the request itself fails. */
export const installSdcpp = () => ask(startSdcppInstall);

const actions = {
  install: () => void installSdcpp().catch(() => undefined),
  cancel: () => void ask(cancelSdcppInstall).catch(() => undefined),
  remove: () => void ask(removeSdcpp).catch(() => undefined),
};

/** Another window may have installed or removed it, or be doing so: ask when this one comes to the front. */
function onFront() {
  if (document.visibilityState === "visible") read();
}

function watchFront(on: boolean) {
  if (typeof window === "undefined") return;
  const change = on ? "addEventListener" : "removeEventListener";
  window[change]("focus", onFront);
  document[change]("visibilitychange", onFront);
}

export function subscribe(listener: () => void) {
  if (listeners.size === 0) watchFront(true);
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) watchFront(false);
  };
}

/** stable-diffusion.cpp's status and install job, read when a screen that shows it opens. */
export function useSdcppInstall(backendOnline = true): UseSdcppInstallReturn {
  const current = useSyncExternalStore(subscribe, () => state, () => state);
  useEffect(() => {
    if (backendOnline) read();
  }, [backendOnline]);
  return { ...current, ...actions };
}

/** Goes up when another program is in use than before: for an effect that reads what a missing engine changes. */
export function useSdcppChanges(): number {
  return useSyncExternalStore(subscribe, () => programs, () => programs);
}
