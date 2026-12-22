import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import { cancelSdcppInstall, getSdcppStatus, removeSdcpp, startSdcppInstall, type SdcppStatus } from "../api/sdcpp";
import type { EngineMissing } from "../types";

const POLL_INTERVAL_MS = 1000;
/** How long the screens may take to read their data again after an install; a request that fails ends no other way. */
export const CHECK_LIMIT_MS = 45_000;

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
let changedAt = 0;
const listeners = new Set<() => void>();

const inUse = (status: SdcppStatus | null) => `${status?.source ?? null} ${status?.path ?? null}`;

function changed() {
  programs += 1;
  changedAt = Date.now();
}

function set(change: Partial<SdcppState>) {
  // The first answer counts too: the catalogues may be older than an install in another window.
  if (change.status && inUse(state.status) !== inUse(change.status)) changed();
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

/** Every screen reads its data again, and the status with it. */
export function recheckSdcpp() {
  changed();
  set({});
  read();
}

/** Whether an install would change which program runs: an own or bundled copy that is good enough stays in use. */
export const installHelps = (status: SdcppStatus) => status.source === null
  || (status.source === "installed" && status.updateAvailable)
  || (status.source === "own" && status.ownBuildOutdated !== null);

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

/** What a screen's data that still misses the engine means once the program is there. ``checking``: it is older than the
 * install, and is being read again. ``still``: it was read again and says the same, or could not be read. */
export type SdcppCheck = "checking" | "still" | null;

/** Null while an install would help. ``of``: the model the gap belongs to, where one component shows several in turn. */
export function useSdcppCheck(gap: EngineMissing | null | undefined, of?: string | null): SdcppCheck {
  const { status } = useSyncExternalStore(subscribe, () => state, () => state);
  const change = useSdcppChanges();
  // Each answer of the backend brings a new object, so another one than at the change was read after it.
  const before = useRef({ change, of, gap });
  if (before.current.change !== change || before.current.of !== of) before.current = { change, of, gap };
  const [late, setLate] = useState(-1);
  const there = gap?.engine === "sdcpp" && gap.installable && status !== null && !status.job.running && !installHelps(status);
  const check = !there ? null : before.current.gap !== gap || late === change ? "still" : "checking";
  useEffect(() => {
    if (check !== "checking") return undefined;
    const timer = setTimeout(() => setLate(change), Math.max(0, changedAt + CHECK_LIMIT_MS - Date.now()));
    return () => clearTimeout(timer);
  }, [check, change]);
  useEffect(() => {
    if (check === "still") read(); // the program may have stopped working since: the status then says why
  }, [check]);
  return check;
}
