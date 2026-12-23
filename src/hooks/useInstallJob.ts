import { useCallback, useEffect, useRef, useState } from "react";
import i18next from "i18next";

import { errorText } from "../utils/errorText";
import { followStatus } from "../utils/statusPolling";

const POLL_INTERVAL_MS = 1500;

/** What every background install job of the backend has. */
interface InstallJob {
  phase: string;
  message: string;
  error: string | null;
  done: boolean;
}

/**
 * One install of the backend. Define it once, outside the hook that uses it, with functions that read the api when
 * they are called, not when the file loads.
 */
export interface InstallSource<Job extends InstallJob, Status, Args extends unknown[]> {
  /** Starts the install, or joins the one that runs. */
  start: (...args: Args) => Promise<Job>;
  readJob: () => Promise<Job>;
  /** What is installed now. */
  readStatus: () => Promise<Status>;
  /** Show how the last install went, too, when the page opens after it finished. */
  showFinished?: boolean;
}

function notAnsweringText(): string {
  return i18next.t("studio:musicStudio.error.offline", {
    defaultValue: "The backend did not answer. Check that it is running, then try again.",
  });
}

function restartedText(): string {
  return i18next.t("chat:studioChat.job.interrupted", { defaultValue: "Interrupted (the app restarted)" });
}

const isRunning = (job: InstallJob) => !job.done && job.phase !== "idle";

/** `fetch` reports a backend that is not there as a TypeError, with a text of the browser's own. */
function startErrorText(err: unknown): string {
  return err instanceof TypeError ? notAnsweringText() : errorText(err);
}

/** A job for panels that show a failure only from the job, when the install never started. */
export function notStartedJob(error: string) {
  return {
    id: "", phase: "error" as const, message: error, error, done: true, packageCurrent: null, packageIndex: 0,
    packageTotal: 0, percent: 0, targetDir: null, startedAt: 0, finishedAt: 0, attempts: [],
  };
}

const failed = <Job extends InstallJob>(job: Job, reason: string): Job => ({
  ...job, phase: "error", done: true, error: reason, message: reason,
});

/**
 * Follows one background install from start to end (FE-4). A failed status request does not end it; five in a row do,
 * and so does a backend that restarted and no longer knows the job. Both leave the job as failed, with the reason.
 * `installing` stays on until the page knows what is installed, so it never offers an install that has just finished.
 *
 * Asks nothing until the page calls `refresh` or `install`. `refresh` reads what is installed and picks up an install
 * that already runs, or failed, so a page shows it wherever it was started.
 */
export function useInstallJob<Job extends InstallJob, Status, Args extends unknown[]>(
  source: InstallSource<Job, Status, Args>,
  onInstalled?: () => void | Promise<void>,
) {
  const [job, setJob] = useState<Job | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [installing, setInstalling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onInstalledRef = useRef(onInstalled);
  onInstalledRef.current = onInstalled;
  /** True from the press on Install (or the pick-up) to the end of the install. */
  const busy = useRef(false);
  const open = useRef(false);
  /** The install the page gave up on, as it was seen last. */
  const lost = useRef<Job | null>(null);
  const stopAsking = useRef<() => void>(() => undefined);
  /** Installs that ended here: an answer about what is installed from before an end is out of date. */
  const ends = useRef(0);

  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
      busy.current = false;
      stopAsking.current();
    };
  }, []);

  const setBusy = useCallback((next: boolean) => {
    busy.current = next;
    setInstalling(next);
  }, []);

  /** One answer, asked for again after a failed request; null after five of them, or when the page is left. */
  const ask = useCallback(<T,>(request: () => Promise<T>) => new Promise<T | null>((resolve) => {
    stopAsking.current();
    const stop = followStatus({
      fetchStatus: request,
      isDone: () => true,
      onStatus: resolve,
      onGiveUp: () => resolve(null),
      intervalMs: POLL_INTERVAL_MS,
      atOnce: true,
    });
    stopAsking.current = () => {
      stop();
      resolve(null);
    };
  }), []);

  const readStatus = useCallback(async (jobKnown?: Promise<boolean>) => {
    const before = ends.current;
    try {
      const next = await source.readStatus();
      if (jobKnown && !(await jobKnown)) return;
      if (ends.current !== before) return;
      setStatus(next);
    } catch {
      // best-effort: the page keeps what it knew
    }
  }, [source]);

  const follow = useCallback((first: Job) => {
    let last = first;
    const fail = (reason: string) => {
      setBusy(false);
      setJob(failed(last, reason));
    };
    const giveUp = () => {
      lost.current = last;
      fail(notAnsweringText());
    };
    const finish = async () => {
      ends.current += 1;
      const installed = await ask(source.readStatus);
      if (installed) setStatus(installed);
      try {
        await onInstalledRef.current?.();
      } catch {
        // best-effort: the next refresh picks the install up
      }
      if (!installed) {
        giveUp();
        return;
      }
      setBusy(false);
      setJob(last);
    };
    stopAsking.current();
    setBusy(true);
    setError(null);
    setJob(first);
    stopAsking.current = followStatus({
      fetchStatus: source.readJob,
      isDone: (next) => next.done || next.phase === "idle",
      onStatus: (next) => {
        if (next.phase === "idle") {
          fail(restartedText());
          void readStatus();
          return;
        }
        last = next;
        if (next.done && next.phase === "done") {
          void finish();
          return;
        }
        setJob(next);
        if (!next.done) return;
        setBusy(false);
        void readStatus();
      },
      onGiveUp: giveUp,
      intervalMs: POLL_INTERVAL_MS,
      atOnce: first.done,
    });
  }, [source, ask, readStatus, setBusy]);

  /** True when what is installed, asked at the same time, can be shown. */
  const pickUp = useCallback(async () => {
    if (busy.current) return true;
    const current = await ask(source.readJob);
    if (!current) return false;
    setError(null);
    const before = lost.current;
    lost.current = null;
    if (current.phase === "done" && !before) {
      // It may have ended after the other question was answered, so that one is asked again.
      const installed = await ask(source.readStatus);
      if (!installed) return false;
      setStatus(installed);
      setJob((shown) => (shown || source.showFinished ? current : null));
      return false;
    }
    // One that ended while the page had lost it ends here the usual way.
    if (isRunning(current) || current.phase === "done") follow(current);
    else if (current.phase === "error") setJob(current);
    // The backend restarted meanwhile. An install that had finished by then was not interrupted.
    else if (before) setJob(before.done ? before : failed(before, restartedText()));
    return true;
  }, [source, ask, follow]);

  // The status waits for the job, so the page never offers an install that is running.
  const refresh = useCallback(() => readStatus(pickUp()), [pickUp, readStatus]);

  const install = useCallback(async (...args: Args) => {
    // What a page that opens is still asking is about the time before this start.
    stopAsking.current();
    lost.current = null;
    setBusy(true);
    setError(null);
    setJob(null);
    try {
      const first = await source.start(...args);
      // A page left meanwhile finds the install again when it opens.
      if (open.current) follow(first);
    } catch (err) {
      // The start may have arrived although its answer did not.
      const current = await source.readJob().catch(() => null);
      if (!open.current) return;
      if (current && isRunning(current)) {
        follow(current);
        return;
      }
      setBusy(false);
      setError(startErrorText(err));
      throw err;
    }
  }, [source, follow, setBusy]);

  return { job, status, installing, error, install, refresh };
}
