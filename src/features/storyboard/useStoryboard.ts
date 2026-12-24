/**
 * State for the open storyboard project: the project and its timeline, edit ops that apply what the
 * server returns (no optimistic updates), undo / redo, and batch polling. A 409 from a stale revision
 * adopts the project the server sent and raises a short notice instead of an error.
 */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  StoryboardApiError,
  cancelStoryboardBatch,
  getStoryboardBatch,
  getStoryboardProject,
  pauseStoryboardBatch,
  redoStoryboard,
  resumeStoryboardBatch,
  runStoryboardOp,
  startStoryboardBatch,
  undoStoryboard,
} from "../../api";
import type {
  JobProgress,
  StoryboardBatchRecord,
  StoryboardBatchWhat,
  VariationCount,
  StoryboardGuide,
  StoryboardOpArgs,
  StoryboardOpName,
  StoryboardPausedProgress,
  StoryboardProject,
  StoryboardProjectPayload,
  StoryboardRunAnyway,
  StoryboardStackOps,
  StoryboardTimeline,
} from "../../types";
import { runAnywayFor } from "./runAnyway";
import { createBusyGate, type BusyGate } from "./busyGate";
import { onlyRunsDiffer, sendAgain } from "./sendAgain";
import { classifyFailure, followedBatch, isBatchPaused, isBatchRunning, waitingRuns } from "./storyboardLogic";
import { saverOf, type SavesBy, type TypedWords } from "./typedWords";
import { createUnsavedTextStore, type UnsavedTextStore } from "./unsavedText";
import { errorText } from "../../utils/errorText";

export const BATCH_POLL_MS = 1500;

export type StoryboardNotice = "conflict" | null;

/** One edit op against the open project; resolves true when it landed. */
export type RunOp = <K extends StoryboardOpName>(name: K, args: StoryboardOpArgs[K]) => Promise<boolean>;

export interface UseStoryboardResult {
  projectId: string | null;
  project: StoryboardProject | null;
  timeline: StoryboardTimeline | null;
  /** The guide block of the newest project payload (stages, quality, coverage, failures, readiness); null until one
   * carries it. Refreshed with every payload, so the tabs read it here instead of asking again. */
  guide?: StoryboardGuide | null;
  /** The ops Undo and Redo would replay now, for their labels (STUDIO-14); null when not known. */
  stackOps?: StoryboardStackOps | null;
  loading: boolean;
  /** Set when a request failed; the message is the server's own words. */
  error: string | null;
  /** True when the project's folder or file is gone (404 on load). */
  notFound: boolean;
  notice: StoryboardNotice;
  dismissNotice: () => void;
  /** True while an op, undo or redo is in flight. */
  busy: boolean;
  batch: StoryboardBatchRecord | null;
  /** Live progress of the running batch (step, elapsed, time left), or a paused batch's steps left; null when none. */
  batchProgress?: JobProgress | StoryboardPausedProgress | null;
  /** True from Pause until the batch stops after its current step (S-M2). */
  pausing?: boolean;
  reload: () => Promise<void>;
  op: <K extends StoryboardOpName>(name: K, args: StoryboardOpArgs[K]) => Promise<boolean>;
  /**
   * Like `op`, but the arguments are worked out from the newest project once the earlier changes have
   * landed (so relative edits add up). Returning null skips the request.
   */
  opFrom: <K extends StoryboardOpName>(
    name: K,
    build: (project: StoryboardProject) => StoryboardOpArgs[K] | null,
  ) => Promise<boolean>;
  /** True when the change was taken back (the hook shows why when it was not). */
  undo: () => Promise<boolean>;
  redo: () => Promise<void>;
  /** `draft`: Make drafts (the fast still model at a smaller size); `what: "final"` redoes the kept shots. */
  startBatch: (
    what: StoryboardBatchWhat, shotIds?: string[], force?: boolean, draft?: boolean | null,
    /** Variations (`more-stills` / `more-clips`): how many per shot, and the take whose picture clips start from. */
    extra?: { count?: VariationCount; takeId?: string },
  ) => Promise<boolean>;
  /** "Run anyway" for the film's too large picture or clip model: every run started here carries it, until the film
   * gets another model, another size or, for clips, another longest shot. */
  runAnyway?: { accepted: (kind: "image" | "video") => boolean; accept: (kind: "image" | "video", yes: boolean) => void };
  /** Storyboard runs of this project waiting for the running one to end (variations queue as whole runs). */
  waitingBatches?: number;
  /** Those runs: the Variations panel shows their steps as placeholders. */
  waitingRuns?: StoryboardBatchRecord[];
  cancelBatch: () => Promise<void>;
  /** Cancel every run waiting behind the running one; the running one goes on. */
  cancelWaiting?: () => Promise<void>;
  /** Stop the running batch after the step in progress; it keeps its remaining steps (S-M1 route). */
  pauseBatch?: () => Promise<void>;
  /** Carry on with the paused batch from its remaining steps. */
  resumeBatch?: () => Promise<boolean>;
  /**
   * Run a project route that answers with the project (attach a song, lyric captions) in the same queue as the
   * ops, against the newest revision; a stale revision adopts the server's project like an op (resolves false).
   * Any other failure rejects, so the caller shows it where it was asked.
   */
  call?: (run: (projectId: string, revision: number) => Promise<StoryboardProjectPayload>) => Promise<boolean>;
  /** Typed text whose save did not land, per field, for this project (S-O, `useUnsavedText`). */
  unsaved?: UnsavedTextStore;
  /** What is typed in the fields that save themselves, until it is in the project (`useTypedText`). */
  typed?: TypedWords;
}

/** State for one project. The project shell is keyed by the id, so a different project gets a fresh hook. */
export function useStoryboard(enabled: boolean, projectId: string | null): UseStoryboardResult {
  const [project, setProject] = useState<StoryboardProject | null>(null);
  const [timeline, setTimeline] = useState<StoryboardTimeline | null>(null);
  const [guide, setGuide] = useState<StoryboardGuide | null>(null);
  const [stackOps, setStackOps] = useState<StoryboardStackOps | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [notice, setNotice] = useState<StoryboardNotice>(null);
  const [busy, setBusy] = useState(false);
  // A blur-save made by a mouse press shows busy only after that press's click, so the click is not lost (busyGate.ts).
  const busyGate = useRef<BusyGate | null>(null);
  useEffect(() => {
    const gate = createBusyGate(setBusy);
    busyGate.current = gate;
    return () => {
      gate.dispose();
      busyGate.current = null;
    };
  }, []);
  const [batch, setBatch] = useState<StoryboardBatchRecord | null>(null);
  const batchRef = useRef<StoryboardBatchRecord | null>(null);
  batchRef.current = batch;
  const [batchProgress, setBatchProgress] = useState<JobProgress | StoryboardPausedProgress | null>(null);
  const [pausing, setPausing] = useState(false);
  const [unsaved] = useState(() => createUnsavedTextStore(projectId));

  const projectRef = useRef<StoryboardProject | null>(null);
  const idRef = useRef<string | null>(projectId);
  const readFailed = useRef(false); // the error shown is a read's: the next read that works clears it
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  idRef.current = projectId;

  // What each yes was given for (``runAnywayFor``): another model, size or length needs its own.
  const [yes, setYes] = useState<Partial<Record<"image" | "video", StoryboardRunAnyway | null>>>({});
  const yesRef = useRef(yes);
  yesRef.current = yes;
  const accepted = useCallback((kind: "image" | "video") => {
    const now = runAnywayFor(projectRef.current, kind);
    return now !== null && JSON.stringify(yesRef.current[kind]) === JSON.stringify(now);
  }, []);
  const accept = useCallback((kind: "image" | "video", on: boolean) => {
    setYes((current) => ({ ...current, [kind]: on ? runAnywayFor(projectRef.current, kind) : null }));
  }, []);
  // The kinds a run of ``what`` makes with a model the yes was given for: a final pass makes its pictures with the
  // film's final model, when it has one.
  const yesFor = useCallback((what: StoryboardBatchWhat) => (["image", "video"] as const).filter((kind) =>
    accepted(kind) && !(kind === "image" && what === "final" && projectRef.current?.defaults.finalImageModel))
    .map((kind) => yesRef.current[kind]!), [accepted]);

  const adopt = useCallback((payload: StoryboardProjectPayload) => {
    // A read that left before a save and arrives after it is older than what is shown: the next save would be refused.
    const shown = projectRef.current;
    if (shown && shown.id === payload.project.id && payload.project.revision < shown.revision) return;
    projectRef.current = payload.project;
    setProject(payload.project);
    setTimeline(payload.timeline);
    setGuide(payload.guide ?? null);
    setStackOps(payload.stackOps ?? null);
    // The running batch, else the next in turn, else one paused (by Pause or a restart) that can still carry on:
    // the bar shows it. A second run waits behind the first, so the newest is not always the one running.
    setBatch((current) => followedBatch(payload.project.batches, current, payload.project.shots));
  }, []);

  const reload = useCallback(async () => {
    const id = idRef.current;
    if (!id) return;
    try {
      const payload = await getStoryboardProject(id);
      if (idRef.current !== id) return;
      adopt(payload);
      // Only a read's own error: a start that was refused still says so while the run in front of it is read.
      if (readFailed.current) setError(null);
      readFailed.current = false;
      setNotFound(false);
    } catch (err) {
      if (idRef.current !== id) return;
      if (err instanceof StoryboardApiError && err.status === 404) {
        setNotFound(true);
        projectRef.current = null;
        setProject(null);
        setTimeline(null);
        setGuide(null);
      } else {
        readFailed.current = true;
        setError(errorText(err));
      }
    }
  }, [adopt]);

  useEffect(() => {
    if (!enabled || !projectId) return;
    let cancelled = false;
    setLoading(true);
    void reload().finally(() => {
      if (!cancelled) setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [enabled, projectId, reload]);

  /** A stale revision adopts the server's project and raises the notice (not when `quiet`); any other failure is an error. */
  const handleFailure = useCallback(
    async (err: unknown, quiet = false) => {
      const outcome = classifyFailure(err);
      if (outcome.kind === "conflict") {
        projectRef.current = outcome.project;
        setProject(outcome.project);
        setStackOps(null);
        if (!quiet) setNotice("conflict");
        await reload();
      } else {
        readFailed.current = false;
        setError(outcome.message);
      }
    },
    [reload],
  );

  /**
   * Run one change after the previous one finished, always against the newest revision. One that something else overtook
   * (a run saved a picture, another window changed another field) is sent again, up to three times, while `again` says so
   * (SF-03): a run saves the shot, the take and its own record within a moment.
   */
  const mutate = useCallback(
    (
      run: (id: string, revision: number, project: StoryboardProject) => Promise<StoryboardProjectPayload> | null,
      again: (before: StoryboardProject, now: StoryboardProject) => boolean,
      rethrow = false,
      quiet = false,
    ): Promise<boolean> => {
      const task = queue.current.then(async () => {
        const id = idRef.current;
        const current = projectRef.current;
        if (!id || !current) return false;
        const send = (at: StoryboardProject, left: number): Promise<StoryboardProjectPayload> | null =>
          run(id, at.revision, at)?.catch((err) => {
            const failure = classifyFailure(err);
            const next = left > 0 && failure.kind === "conflict" && again(current, failure.project) ? send(failure.project, left - 1) : null;
            if (!next) throw err;
            return next;
          }) ?? null;
        const request = send(current, 3);
        if (!request) return false;
        const gate = busyGate.current;
        if (gate) gate.begin();
        else setBusy(true);
        try {
          adopt(await request);
          setError(null);
          return true;
        } catch (err) {
          // `call` hands every failure but a stale revision back to its caller, to show where it was asked.
          const kind = classifyFailure(err).kind;
          if (rethrow && kind !== "conflict") throw err;
          // Read by a field whose save this was, right after the change resolves false (useUnsavedText).
          unsaved.lastFailure = kind === "conflict" ? "conflict" : "failed";
          unsaved.lastReason = err instanceof StoryboardApiError && err.status > 0 ? err.message : null;
          await handleFailure(err, quiet);
          return false;
        } finally {
          if (gate) gate.end();
          else setBusy(false);
        }
      });
      queue.current = task.catch(() => false);
      return task;
    },
    [adopt, handleFailure, unsaved],
  );

  const op = useCallback(
    <K extends StoryboardOpName>(name: K, args: StoryboardOpArgs[K]) =>
      mutate((id, revision) => runStoryboardOp(id, revision, name, args), (before, now) => sendAgain(before, now, name, args)),
    [mutate],
  );

  const opFrom = useCallback(
    <K extends StoryboardOpName>(name: K, build: (project: StoryboardProject) => StoryboardOpArgs[K] | null) =>
      mutate((id, revision, project) => {
        const args = build(project);
        return args ? runStoryboardOp(id, revision, name, args) : null;
      }, (before, now) => {
        const args = build(now);
        return args !== null && sendAgain(before, now, name, args);
      }),
    [mutate],
  );

  // Typed words: a stale revision is no news to the person here, since `typed` reads the project and sends again.
  const [saves] = useState<SavesBy>(() => ({
    async send(build) {
      const landed = await mutate((id, revision, current) => {
        const edit = build(current);
        return edit ? runStoryboardOp(id, revision, edit[0], edit[1]) : null;
      }, () => false, false, true); // `typed` sends again by itself
      return landed ? projectRef.current : null;
    },
    failure: () => ({ kind: unsaved.lastFailure, reason: unsaved.lastReason }),
    async read() {
      try {
        adopt(await getStoryboardProject(projectId ?? ""));
        return projectRef.current;
      } catch {
        return null;
      }
    },
  }));
  const [typed] = useState(() => saverOf(projectId ?? "", saves));
  // With the drawing, not after it: a key pressed in between would be typed over a text `typed` does not know.
  useLayoutEffect(() => {
    if (project) typed.see(project, saves);
  }, [project, typed, saves]);
  useEffect(() => {
    if (notFound) typed.forget();
  }, [notFound, typed]);
  useEffect(() => {
    if (enabled) typed.retry(); // the backend is back
  }, [enabled, typed]);

  const undo = useCallback(() => mutate((id, rev) => undoStoryboard(id, rev), onlyRunsDiffer), [mutate]);
  const redo = useCallback(async () => void (await mutate((id, rev) => redoStoryboard(id, rev), onlyRunsDiffer)), [mutate]);

  // In the same queue as the changes (FE-19): a start sent before the one ahead of it was answered went out at an old
  // revision, which the backend refuses, and its late answer could take the run waiting behind it off the screen.
  // The run in front saves what it makes, which raises the revision too: a start refused only for that is asked again
  // for the project as it is then, whatever its revision. The start names its shots, and the backend says what of them
  // cannot be made, so it lands or says why; with a revision each time, slow answers lost it (QA 2 E).
  const startBatch = useCallback(
    (what: StoryboardBatchWhat, shotIds?: string[], force = false, draft: boolean | null = false, extra?: { count?: VariationCount; takeId?: string }) => {
      setError(null);
      const task = queue.current.then(async () => {
        const id = idRef.current;
        for (let again = false; ; again = true) {
          const current = projectRef.current;
          if (!id || !current || idRef.current !== id) return false;
          try {
            const started = await startStoryboardBatch(id, {
              revision: again ? null : current.revision, what, shotIds, force, draft, ...extra, runAnyway: yesFor(what),
            });
            // A run started while another runs waits its turn (`queued`): the bar keeps following the running one, and
            // the project is read again, whatever is shown, so it follows the running one and counts the run waiting.
            const waits = started.batch.state === "queued";
            if (!waits || !isBatchRunning(batchRef.current)) setBatch(started.batch);
            const shown = projectRef.current;
            if (shown && shown.revision < started.revision) projectRef.current = { ...shown, revision: started.revision };
            if (waits || again) void reload();
            return true;
          } catch (err) {
            const failure = classifyFailure(err);
            if (failure.kind !== "conflict" || again) {
              await handleFailure(err);
              return false;
            }
            projectRef.current = failure.project;
          }
        }
      });
      queue.current = task.catch(() => false);
      return task;
    },
    [yesFor, handleFailure, reload],
  );

  // Runs asked to cancel while they wait: off the bar at once, before the next read shows them cancelled.
  const [dropped, setDropped] = useState<ReadonlySet<string>>(() => new Set());
  const waiting = useMemo(() => waitingRuns(project?.batches, batch?.id, dropped), [project, batch?.id, dropped]);
  const cancelWaiting = useCallback(async () => {
    const id = idRef.current;
    if (!id || waiting.length === 0) return;
    setDropped((current) => new Set([...current, ...waiting.map((b) => b.id)]));
    try {
      await Promise.all(waiting.map((b) => cancelStoryboardBatch(id, b.id)));
      await reload();
    } catch (err) {
      setError(errorText(err));
    }
  }, [waiting, reload]);

  const cancelBatch = useCallback(async () => {
    const id = idRef.current;
    if (!id || !batch) return;
    try {
      await cancelStoryboardBatch(id, batch.id);
      // Nothing polls a paused batch: read the cancelled record and the project back now.
      if (isBatchPaused(batch)) {
        setBatchProgress(null);
        await reload();
      }
    } catch (err) {
      setError(errorText(err));
    }
  }, [batch, reload]);

  const pauseBatch = useCallback(async () => {
    const id = idRef.current;
    if (!id || !batch || !isBatchRunning(batch)) return;
    try {
      await pauseStoryboardBatch(id, batch.id);
      setPausing(true);
    } catch (err) {
      setError(errorText(err));
    }
  }, [batch]);

  const resumeBatch = useCallback(async () => {
    const id = idRef.current;
    const current = projectRef.current;
    if (!id || !current || !batch || !isBatchPaused(batch)) return false;
    const resume = (revision: number) => resumeStoryboardBatch(id, batch.id, revision, yesFor(batch.what));
    let shown = current;
    try {
      // It names the run, so what else changed does not matter to it, as long as the run still waits (SF-03).
      const resumed = await resume(current.revision).catch((err) => {
        const failure = classifyFailure(err);
        if (failure.kind !== "conflict" || !isBatchPaused(failure.project.batches.find((b) => b.id === batch.id) ?? null)) throw err;
        shown = failure.project;
        return resume(shown.revision);
      });
      setBatch(resumed.batch);
      setBatchProgress(null);
      projectRef.current = { ...shown, revision: resumed.revision };
      if (shown !== current) void reload();
      setError(null);
      return true;
    } catch (err) {
      await handleFailure(err);
      return false;
    }
  }, [batch, handleFailure, reload, yesFor]);

  const call = useCallback(
    (run: (projectId: string, revision: number) => Promise<StoryboardProjectPayload>) => mutate((id, revision) => run(id, revision), onlyRunsDiffer, true),
    [mutate],
  );

  // Poll the batch while it runs; reload the project when its revision moved (new takes) and at the end.
  const batchId = batch?.id ?? null;
  const running = isBatchRunning(batch);
  useEffect(() => {
    if (!enabled || !projectId || !batchId || !running) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const status = await getStoryboardBatch(projectId, batchId);
        if (stopped) return;
        setBatch(status.batch);
        const live = isBatchRunning(status.batch);
        setBatchProgress(live || isBatchPaused(status.batch) ? status.progress ?? null : null);
        if (!live) setPausing(false);
        const moved = status.revision !== projectRef.current?.revision;
        if (moved || !isBatchRunning(status.batch)) await reload();
        if (!stopped && isBatchRunning(status.batch)) timer = setTimeout(() => void tick(), BATCH_POLL_MS);
      } catch (err) {
        if (!stopped) {
          readFailed.current = true;
          setError(errorText(err));
          timer = setTimeout(() => void tick(), BATCH_POLL_MS * 2);
        }
      }
    };
    timer = setTimeout(() => void tick(), BATCH_POLL_MS);
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }, [enabled, projectId, batchId, running, reload]);

  // A paused batch is not polled: read its bar data (steps left, time left) once.
  const paused = isBatchPaused(batch);
  useEffect(() => {
    if (!enabled || !projectId || !batchId || !paused) return;
    let stopped = false;
    getStoryboardBatch(projectId, batchId)
      .then((status) => {
        if (!stopped && isBatchPaused(status.batch)) setBatchProgress(status.progress ?? null);
      })
      .catch(() => undefined);
    return () => {
      stopped = true;
    };
  }, [enabled, projectId, batchId, paused]);

  return {
    projectId,
    project,
    timeline,
    guide,
    stackOps,
    loading,
    error,
    notFound,
    notice,
    dismissNotice: () => setNotice(null),
    busy,
    batch,
    batchProgress,
    pausing,
    reload,
    op,
    opFrom,
    undo,
    redo,
    startBatch,
    runAnyway: { accepted, accept },
    waitingBatches: waiting.length,
    waitingRuns: waiting,
    cancelBatch,
    cancelWaiting,
    pauseBatch,
    resumeBatch,
    call,
    unsaved,
    typed,
  };
}
