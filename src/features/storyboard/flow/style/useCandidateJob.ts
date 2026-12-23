/**
 * One reference's candidate job on the Style and Cast steps: start it, follow it until it ends (the project is read
 * again whenever a picture lands, so the tiles fill in one by one), cancel it, and pick up a job that was already
 * running when the step opened. The price of the next go is read for the time line.
 */
import { useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { requestStoryboardCandidates } from "../../../../api";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import type { StoryboardCandidateJob } from "../../../../types";
import { memoryRefusalText } from "../../../../utils/memoryRefusal";
import { askUntilAnswered } from "../../askUntilAnswered";
import { FilmAdviceContext } from "../../FilmModelAdvice";
import type { UseStoryboardResult } from "../../useStoryboard";
import { cancelCandidateJob, getCandidateJob, listCandidateJobs, priceCandidates, type CandidatePrice } from "./candidatesApi";
import { activeJobFor, jobActive } from "./flowRefsLogic";

export const POLL_MS = 1500;

export interface UseCandidateJob {
  job: StoryboardCandidateJob | null;
  active: boolean;
  error: string | null;
  price: CandidatePrice | null;
  /** No picture model can run: Make is off, and the time line says why. */
  noModel: boolean;
  /** `ref`: the reference, when it was made just now. */
  start: (count: number, prompt: string, ref?: string) => Promise<boolean>;
  cancel: () => Promise<void>;
  /** The person's "Run anyway" for the priced model at the priced size, when it is probably too large; another needs its own. */
  runAnyway: { accepted: boolean; accept: (yes: boolean) => void };
}

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function useCandidateJob(story: UseStoryboardResult, projectId: string, refId: string | null, count: number): UseCandidateJob {
  const [job, setJob] = useState<StoryboardCandidateJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [price, setPrice] = useState<CandidatePrice | null>(null);
  const made = useRef(0);
  const asking = useRef(false); // a double click asks once
  const reload = useRef(story.reload);
  reload.current = story.reload;

  // A job that was running when the step opened (or before a reload) is followed again.
  useEffect(() => {
    if (!refId) return;
    let live = true;
    listCandidateJobs(projectId)
      .then((jobs) => {
        const running = activeJobFor(jobs, refId);
        if (live && running) {
          made.current = running.made.length;
          setJob(running);
        }
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [projectId, refId]);

  const active = jobActive(job);
  const jobId = job?.id ?? null;
  useEffect(() => {
    if (!active || !jobId) return;
    let live = true;
    const timer = setInterval(() => {
      getCandidateJob(projectId, jobId)
        .then((next) => {
          if (!live) return;
          if (next.made.length !== made.current || !jobActive(next)) {
            made.current = next.made.length;
            void reload.current();
          }
          setJob(next);
          if (next.state === "failed") setError(memoryRefusalText(next.errorSay) ?? next.error ?? null);
        })
        .catch(() => undefined);
    }, POLL_MS);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [active, jobId, projectId]);

  // The price of the next go (model, size, time); read again when the count, a finished job, an engine, the film's
  // picture model or the picture models that can run change it, and when it was not answered.
  const finished = job && !active ? job.id : null;
  const engineChanges = useSdcppChanges();
  const filmModel = story.project?.defaults.imageModel ?? null;
  const canRun = useContext(FilmAdviceContext).image.filter((row) => row.availableLocally && !row.engineMissing).map((row) => row.id).join();
  useEffect(() => {
    if (!refId) return;
    let live = true;
    const stop = askUntilAnswered(async () => {
      const answer = await priceCandidates(projectId, refId, count).catch(() => null);
      if (live) setPrice(answer);
      return answer !== null;
    }, 0);
    return () => {
      live = false;
      stop();
    };
  }, [projectId, refId, count, finished, engineChanges, filmModel, canRun]);

  const [yes, setYes] = useState<string | null>(null);
  const named = price?.tooLarge && price.model
    ? JSON.stringify({ kind: "image", model: price.model, width: price.width, height: price.height }) : null;
  const accepted = named !== null && yes === named;
  const accept = useCallback((on: boolean) => setYes(on ? named : null), [named]);

  const start = useCallback(
    async (n: number, prompt: string, ref = refId) => {
      if (!ref || asking.current) return false;
      asking.current = true;
      setError(null);
      try {
        const answer = await requestStoryboardCandidates(projectId, { refId: ref, count: n, prompt, ...(accepted ? { runAnyway: JSON.parse(named!) } : {}) });
        made.current = 0;
        setJob(answer.job);
        return true;
      } catch (err) {
        setError(message(err));
        // Refused for its model: the price says which one and why, in the app's language.
        priceCandidates(projectId, ref, n).then(setPrice, () => undefined);
        return false;
      } finally {
        asking.current = false;
      }
    },
    [projectId, refId, accepted, named],
  );

  const cancel = useCallback(async () => {
    if (!jobId) return;
    try {
      await cancelCandidateJob(projectId, jobId);
    } catch (err) {
      setError(message(err));
    }
  }, [projectId, jobId]);

  return { job, active, error, price, noModel: Boolean(price?.waiting || price?.missing?.length), runAnyway: useMemo(() => ({ accepted, accept }), [accepted, accept]), start, cancel };
}
