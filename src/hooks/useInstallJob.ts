import { useCallback, useEffect, useRef, useState } from "react";
import i18next from "i18next";

import { followStatus } from "../utils/statusPolling";

const POLL_INTERVAL_MS = 1500;

/** What every background install job of the backend has. */
interface InstallJob {
  phase: string;
  message: string;
  error: string | null;
  done: boolean;
}

/** One install of the backend. Define it once, outside the hook that uses it. */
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
  if (err instanceof TypeError) return notAnsweringText();
  return err instanceof Error ? err.message : String(err);
}

/** A job for panels that show a failure only from the job, when the install never started. */
export function notStartedJob(error: string) {
  return {
    id: "", phase: "error" as const, message: error, error, done: true, packageCurrent: null, packageIndex: 0,
    packageTotal: 0, percent: 0, targetDir: null, startedAt: 0, finishedAt: 0, attempts: [],
  };
}

/**
 * Follows one background install from start to end (FE-4). A failed status request does not end it; five in a row do,
 * and so does a backend that restarted and no longer knows the job. Both leave the job as failed, with the reason.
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
  const stopFollowing = useRef<() => void>(() => undefined);

  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
      busy.current = false;
      stopFollowing.current();
    };
  }, []);

  const setBusy = useCallback((next: boolean) => {
    busy.current = next;
    setInstalling(next);
  }, []);

  const readStatus = useCallback(async (meanwhile?: Promise<void>) => {
    try {
      const next = await source.readStatus();
      await meanwhile;
      setStatus(next);
    } catch {
      // best-effort: the page keeps what it knew
    }
  }, [source]);

  const follow = useCallback((first: Job) => {
    const lose = (reason: string) => {
      setBusy(false);
      setJob((last) => last && { ...last, phase: "error", done: true, error: reason, message: reason });
    };
    const end = async (last: Job) => {
      setBusy(false);
      await readStatus();
      try {
        if (last.phase === "done") await onInstalledRef.current?.();
      } catch {
        // best-effort: the next refresh picks the install up
      }
    };
    stopFollowing.current();
    setBusy(true);
    setError(null);
    setJob(first);
    stopFollowing.current = followStatus({
      fetchStatus: source.readJob,
      isDone: (next) => next.done || next.phase === "idle",
      onStatus: (next) => {
        if (next.phase === "idle") {
          lose(restartedText());
          void readStatus();
          return;
        }
        setJob(next);
        if (next.done) void end(next);
      },
      onGiveUp: () => lose(notAnsweringText()),
      intervalMs: POLL_INTERVAL_MS,
    });
  }, [source, readStatus, setBusy]);

  const pickUp = useCallback(async () => {
    if (busy.current) return;
    const current = await source.readJob().catch(() => null);
    if (!current || busy.current || !open.current) return;
    if (isRunning(current)) follow(current);
    else if (current.phase === "error" || (current.done && source.showFinished)) setJob(current);
  }, [source, follow]);

  // The status waits for the job, so the page never offers an install that is running.
  const refresh = useCallback(() => readStatus(pickUp()), [pickUp, readStatus]);

  const install = useCallback(async (...args: Args) => {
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
