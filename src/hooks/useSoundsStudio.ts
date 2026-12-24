/**
 * The Sounds mode's form and run: the form, the estimate (refreshed 300 ms after an input changes), the
 * run lifecycle, progress polling (the same music progress tracker) and cancel. A finished run adds its sounds
 * to the session list; the Library list is refreshed because the backend saves every sound.
 */
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { estimateMusicRun, generateSound, MusicApiError } from "../api";
import type { MusicEstimateResponse, MusicLibraryItem, MusicModelVariant, MusicRuntimeStatus } from "../types";
import {
  INITIAL_SOUND_RUN,
  buildSoundPayload,
  clampSoundSeconds,
  clampSoundSteps,
  defaultSoundForm,
  soundLimits,
  soundRunReducer,
  validateSoundForm,
  type SoundForm,
} from "../features/music/soundsLogic";
import { classifyMusicError, savedResult } from "../features/music/musicLogic";
import { useKeptState } from "./useKeptState";
import { useMusicRun } from "./useMusicRun";

const ESTIMATE_DEBOUNCE_MS = 300;

export interface UseSoundsStudioInput {
  backendOnline: boolean;
  variant: MusicModelVariant | null;
  runtime: MusicRuntimeStatus | null;
  refreshRuntime: () => Promise<void>;
  refreshLibrary: () => Promise<void>;
}

export function useSoundsStudio({ backendOnline, variant, runtime, refreshRuntime, refreshLibrary }: UseSoundsStudioInput) {
  // Null until the person changes something; there again when the page is loaded again (SND-11).
  const [kept, setKept] = useKeptState<SoundForm | null>("chaosengine.soundForm.v1", null);
  const form = useMemo<SoundForm>(() => ({ ...defaultSoundForm(variant), ...kept }), [kept, variant]);
  const formNow = useRef(form);
  formNow.current = form;
  const [estimate, setEstimate] = useState<MusicEstimateResponse | null>(null);
  const [run, dispatch] = useReducer(soundRunReducer, INITIAL_SOUND_RUN);
  const { progress, begin, over, cancel: cancelRun } = useMusicRun({
    mode: "sounds",
    backendOnline,
    running: run.running,
    onFound: (found) => dispatch({ type: "start", at: found.at, form: formNow.current }),
    onEnd: (end) => {
      if (end && !end.cancelled) dispatch({ type: "succeeded", results: end.items.map((item) => savedResult(item)) });
      else dispatch({ type: "failed", message: end ? "cancelled" : "", status: end ? 409 : null });
      void refreshLibrary();
      void refreshRuntime();
    },
  });
  const lastVariantId = useRef<string | null>(null);
  const variantId = variant?.id ?? null;
  const limits = soundLimits(variant);

  // An untouched form follows the model (or the catalog arriving); a touched one keeps its text and settings but its
  // length is brought inside the model's own range (Small stops at 11 s, the full model at 47 s).
  // Steps belong to a model (Small's 8 is not 1.0's 100): another model goes back to its own default steps.
  useEffect(() => {
    if (!variant) return;
    const modelChanged = lastVariantId.current !== null && lastVariantId.current !== variant.id;
    lastVariantId.current = variant.id;
    setKept((previous) => {
      if (!previous) return previous;
      const seconds = clampSoundSeconds(previous.seconds, variant);
      const steps = modelChanged ? null : clampSoundSteps(previous.steps, variant);
      return seconds === previous.seconds && steps === previous.steps ? previous : { ...previous, seconds, steps };
    });
  }, [variant, setKept]);

  const setForm = useCallback((patch: Partial<SoundForm>) => {
    dispatch({ type: "dismiss" });
    setKept((previous) => ({ ...(previous ?? formNow.current), ...patch }));
  }, [setKept]);

  const replaceForm = useCallback((next: SoundForm) => {
    dispatch({ type: "dismiss" });
    setKept(next);
  }, [setKept]);

  const { seconds, variations, steps } = form;
  const loadedModel = runtime?.sound?.loadedModel ?? null;
  useEffect(() => {
    setEstimate(null);
  }, [variantId]);
  useEffect(() => {
    if (!backendOnline || !variantId || run.running || !(seconds >= limits.min && seconds <= limits.max)) return;
    // A steps value outside the row's range is refused by the backend; the form shows why, and the strip waits.
    if (steps !== null && clampSoundSteps(steps, variant) === null) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      estimateMusicRun(variantId, seconds, variations, controller.signal, steps)
        .then(setEstimate)
        .catch(() => {
          if (!controller.signal.aborted) setEstimate(null);
        });
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [backendOnline, variantId, seconds, variations, steps, loadedModel, run.running, limits.min, limits.max, variant]);

  const generate = useCallback(
    async (formOverride?: SoundForm) => {
      const next = formOverride ?? form;
      if (!variantId || validateSoundForm(next, variant).length > 0 || run.running) return;
      const at = Date.now();
      const runId = begin(at);
      dispatch({ type: "start", at, form: next });
      try {
        const response = await generateSound({ ...buildSoundPayload(next, variantId), runId });
        over(runId);
        dispatch({
          type: "succeeded",
          results: response.items.map((item: MusicLibraryItem) => ({ item, jobSeconds: response.seconds, seed: item.seed ?? response.seed })),
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        const status = err instanceof MusicApiError ? err.status : null;
        over(runId, classifyMusicError(message, status).kind === "offline");
        dispatch({ type: "failed", message, status, copy: err instanceof MusicApiError ? err.copy : null });
      }
      void refreshLibrary();
      void refreshRuntime();
    },
    [form, variant, variantId, run.running, begin, over, refreshLibrary, refreshRuntime],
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

  return { form, setForm, replaceForm, estimate, run, running: run.running, progress, generate, cancel, dismissError, forgetResults, addSaved };
}
