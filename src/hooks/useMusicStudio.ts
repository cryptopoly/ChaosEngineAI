/**
 * The Music Studio's form and run: the form with the spec's defaults, the estimate (refreshed 300 ms after
 * an input changes), the generation lifecycle (a reducer), progress polling and cancel. A finished run adds
 * its tracks to the session list; the Library list is refreshed because the backend saves every track.
 */
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { estimateMusicRun, generateMusic, MusicApiError } from "../api";
import type { MusicEstimateResponse, MusicLibraryItem, MusicModelVariant, MusicRuntimeStatus } from "../types";
import {
  INITIAL_GENERATION,
  SECONDS_MAX,
  SECONDS_MIN,
  buildPayload,
  classifyMusicError,
  defaultForm,
  generationReducer,
  savedResult,
  validateForm,
  type MusicForm,
} from "../features/music/musicLogic";
import { useKeptState } from "./useKeptState";
import { useMusicRun } from "./useMusicRun";

const ESTIMATE_DEBOUNCE_MS = 300;

export interface UseMusicStudioInput {
  backendOnline: boolean;
  variant: MusicModelVariant | null;
  runtime: MusicRuntimeStatus | null;
  refreshRuntime: () => Promise<void>;
  refreshLibrary: () => Promise<void>;
}

export function useMusicStudio({ backendOnline, variant, runtime, refreshRuntime, refreshLibrary }: UseMusicStudioInput) {
  // Null until the person changes something: until then the form follows the model's own defaults. It is there again when
  // the page is loaded again (SND-11).
  const [kept, setKept] = useKeptState<MusicForm | null>("chaosengine.musicForm.v1", null);
  const form = useMemo<MusicForm>(() => ({ ...defaultForm(variant), ...kept }), [kept, variant]);
  const formNow = useRef(form);
  formNow.current = form;
  const [estimate, setEstimate] = useState<MusicEstimateResponse | null>(null);
  const [generation, dispatch] = useReducer(generationReducer, INITIAL_GENERATION);
  const running = generation.phase === "running";
  const variantId = variant?.id ?? null;
  const { progress, begin, over, cancel: cancelRun } = useMusicRun({
    mode: "music",
    backendOnline,
    running,
    onFound: (run) => dispatch({ type: "start", at: run.at, form: formNow.current }),
    onEnd: (end) => {
      if (end && !end.cancelled) dispatch({ type: "succeeded", results: end.items.map((item) => savedResult(item)) });
      else dispatch({ type: "failed", error: end ? classifyMusicError("cancelled", 409) : classifyMusicError("", null) });
      void refreshLibrary();
      void refreshRuntime();
    },
  });

  // An error from the last run goes away with the next edit (it described the old settings).
  const setForm = useCallback((patch: Partial<MusicForm>) => {
    dispatch({ type: "dismiss" });
    setKept((previous) => ({ ...(previous ?? formNow.current), ...patch }));
  }, [setKept]);

  const replaceForm = useCallback((next: MusicForm) => {
    dispatch({ type: "dismiss" });
    setKept(next);
  }, [setKept]);

  // The estimate follows the inputs that change it; it also refreshes when the model loads or a run ends.
  const seconds = form.seconds;
  const variations = form.variations;
  const loadedModel = runtime?.loadedModel ?? null;
  // Another model's estimate is not this model's: drop it until the new one comes back.
  useEffect(() => {
    setEstimate(null);
  }, [variantId]);
  useEffect(() => {
    if (!backendOnline || !variantId || running || !(seconds >= SECONDS_MIN && seconds <= SECONDS_MAX)) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      estimateMusicRun(variantId, seconds, variations, controller.signal)
        .then(setEstimate)
        .catch(() => {
          // No estimate then ("unknown until the first run"), never the last one's.
          if (!controller.signal.aborted) setEstimate(null);
        });
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [backendOnline, variantId, seconds, variations, loadedModel, running]);

  const generate = useCallback(
    async (formOverride?: MusicForm) => {
      const run = formOverride ?? form;
      if (!variantId || validateForm(run, variant).length > 0 || running) return;
      const at = Date.now();
      const runId = begin(at);
      dispatch({ type: "start", at, form: run });
      try {
        const response = await generateMusic({ ...buildPayload(run, variantId), runId });
        over(runId);
        dispatch({
          type: "succeeded",
          results: response.items.map((item: MusicLibraryItem) => ({
            item,
            jobSeconds: response.seconds,
            seed: item.seed ?? response.seed,
          })),
        });
      } catch (err) {
        const status = err instanceof MusicApiError ? err.status : null;
        const error = classifyMusicError(err instanceof Error ? err.message : String(err), status, err instanceof MusicApiError ? err.copy : null);
        over(runId, error.kind === "offline");
        dispatch({ type: "failed", error });
      }
      void refreshLibrary();
      void refreshRuntime();
    },
    [form, variant, variantId, running, begin, over, refreshLibrary, refreshRuntime],
  );

  const cancel = useCallback(async () => {
    dispatch({ type: "cancelRequested" });
    await cancelRun();
  }, [cancelRun]);

  const dismissError = useCallback(() => dispatch({ type: "dismiss" }), []);
  const forgetResults = useCallback((ids: string[]) => dispatch({ type: "forget", ids }), []);
  /** A track that could not be saved when it was made is in the Library now: it joins this session's results. */
  const addSaved = useCallback(
    (item: MusicLibraryItem) => dispatch({ type: "saved", result: savedResult(item) }),
    [],
  );

  return { form, setForm, replaceForm, estimate, generation, running, progress, generate, cancel, dismissError, forgetResults, addSaved };
}
