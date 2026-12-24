/**
 * Sounds mode of the Music Studio: the form and its limits, validation, the request, the plain readiness
 * answer ("what stands between you and a sound"), and the run state. Sounds are short clips from Stable Audio
 * Open (Small: 1 to 11 s, 1.0: 1 to 47 s; each catalog row carries its own limits); the models are gated, so
 * readiness also asks whether the licence was accepted.
 */
import type { MusicLibraryItem, MusicModelVariant, MusicResult, MusicSoundPayload, MusicStepsOptions, MusicWeightCopyInfo } from "../../types";
import { characters, classifyMusicError, SEED_MAX, type MusicErrorInfo } from "./musicLogic";

/** Limits used when no model row is known yet (Small's, the default sound model). */
export const SOUND_SECONDS_MIN = 1;
export const SOUND_SECONDS_MAX = 11;
export const SOUND_CAPTION_MAX = 300;

type SoundRange = Partial<Pick<MusicModelVariant, "minSeconds" | "maxSeconds">> | null | undefined;

export interface SoundLimits {
  min: number;
  max: number;
}

/** The selected model's own length range (`minSeconds` / `maxSeconds` of its catalog row). */
export function soundLimits(variant?: SoundRange): SoundLimits {
  const min = Number(variant?.minSeconds);
  const max = Number(variant?.maxSeconds);
  return {
    min: Number.isFinite(min) && min > 0 ? min : SOUND_SECONDS_MIN,
    max: Number.isFinite(max) && max > 0 ? max : SOUND_SECONDS_MAX,
  };
}

export function clampSoundSeconds(seconds: number, variant?: SoundRange): number {
  const { min, max } = soundLimits(variant);
  if (!Number.isFinite(seconds)) return Math.min(5, max);
  return Math.min(max, Math.max(min, seconds));
}
type StepsRow = Partial<Pick<MusicModelVariant, "stepsOptions" | "defaultSettings">> | null | undefined;

/** The row's allowed steps, or `null` when the row has no steps setting (no catalog data yet). */
export function soundStepsOptions(variant?: StepsRow): MusicStepsOptions | null {
  const options = variant?.stepsOptions;
  return options && Number.isFinite(options.min) && Number.isFinite(options.max) ? options : null;
}

/** The row's own step count (the model author's setting), the one its estimate was timed at. */
export function soundDefaultSteps(variant?: StepsRow): number | null {
  const steps = Number(variant?.defaultSettings?.steps);
  return Number.isInteger(steps) && steps > 0 ? steps : null;
}

/** The steps a run would use: the chosen number, else the row's default. */
export function effectiveSoundSteps(form: Pick<SoundForm, "steps">, variant?: StepsRow): number | null {
  return form.steps ?? soundDefaultSteps(variant);
}

/** `steps` as a number the row accepts, else `null` (use the row's default). */
export function clampSoundSteps(steps: number | null | undefined, variant?: StepsRow): number | null {
  const options = soundStepsOptions(variant);
  if (steps == null || !options || !Number.isInteger(steps)) return null;
  return steps >= options.min && steps <= options.max ? steps : null;
}

export const SOUND_VARIATION_CHOICES = [1, 2, 4] as const;
/** Pack size shown on the Models page (the install is about 0.9 GB of Python packages). */
export const SOUNDS_PACK_GB = 1;
/** On an NVIDIA GPU the pack carries the CUDA build of PyTorch (FU-274, measured on Windows). */
export const SOUNDS_PACK_GB_CUDA = 6.4;

export function soundsPackGb(lane: string | null | undefined): number {
  return lane === "cuda" ? SOUNDS_PACK_GB_CUDA : SOUNDS_PACK_GB;
}

export interface SoundForm {
  caption: string;
  /** Optional; names the file and its tags. */
  title: string;
  seconds: number;
  loop: boolean;
  variations: 1 | 2 | 4;
  /** `null` = a new random seed every run. */
  seed: number | null;
  /** Diffusion steps; `null` = the model's own default (not sent). */
  steps: number | null;
}

export type SoundIssue = "captionEmpty" | "captionTooLong" | "secondsRange" | "seedRange" | "variations" | "stepsRange";

export function defaultSoundForm(variant?: (Pick<MusicModelVariant, "defaultSettings"> & SoundRange) | null): SoundForm {
  const seconds = Number(variant?.defaultSettings?.seconds);
  const { min, max } = soundLimits(variant);
  return {
    caption: "",
    title: "",
    seconds: Number.isFinite(seconds) && seconds >= min && seconds <= max ? seconds : Math.min(5, max),
    loop: Boolean(variant?.defaultSettings?.loop),
    variations: 1,
    seed: null,
    steps: null,
  };
}

export function validateSoundForm(form: SoundForm, variant?: SoundRange & StepsRow): SoundIssue[] {
  const { min, max } = soundLimits(variant);
  const issues: SoundIssue[] = [];
  if (!form.caption.trim()) issues.push("captionEmpty");
  else if (characters(form.caption) > SOUND_CAPTION_MAX) issues.push("captionTooLong");
  if (!Number.isFinite(form.seconds) || form.seconds < min || form.seconds > max) issues.push("secondsRange");
  if (form.seed !== null && (!Number.isInteger(form.seed) || form.seed < 0 || form.seed > SEED_MAX)) issues.push("seedRange");
  if (!(SOUND_VARIATION_CHOICES as readonly number[]).includes(form.variations)) issues.push("variations");
  const options = soundStepsOptions(variant);
  if (form.steps !== null && (!Number.isInteger(form.steps) || (options && (form.steps < options.min || form.steps > options.max)))) issues.push("stepsRange");
  return issues;
}

export function buildSoundPayload(form: SoundForm, modelId: string | null): MusicSoundPayload {
  const payload: MusicSoundPayload = {
    modelId,
    caption: form.caption.trim(),
    seconds: form.seconds,
    loop: form.loop,
    variations: form.variations,
  };
  if (form.title.trim()) payload.title = form.title.trim();
  if (form.seed !== null) payload.seed = form.seed;
  if (form.steps !== null) payload.steps = form.steps;
  return payload;
}

/** "Make another like this" for a sound in the Library. */
export function soundFormFromItem(item: MusicLibraryItem, variant?: SoundRange & StepsRow): SoundForm {
  const seconds = clampSoundSeconds(Math.round(item.durationS ?? 5), variant);
  const steps = clampSoundSteps(item.steps, variant);
  return {
    caption: item.caption ?? "",
    title: "",
    seconds,
    loop: Boolean(item.loop),
    variations: 1,
    seed: item.seed ?? null,
    // The row's own default stays unset, so the run follows the row.
    steps: steps !== null && steps === soundDefaultSteps(variant) ? null : steps,
  };
}

export function againSoundForm(form: SoundForm): SoundForm {
  return { ...form, seed: null };
}

export function varySoundForm(form: SoundForm, seed: number): SoundForm {
  return { ...form, seed: Math.min(SEED_MAX, seed + 1) };
}

// ---------------------------------------------------------------------------
// Readiness
// ---------------------------------------------------------------------------

export type SoundBlocker = "offline" | "loading" | "unsupported" | "licence" | "pack" | "download" | "textEncoder" | null;

export interface SoundReadinessInput {
  catalogLoaded: boolean;
  variant: MusicModelVariant | null;
  packInstalled: boolean;
  unavailableReason: string | null;
  licenceAccepted: boolean;
}

/** The first thing missing before a sound can be made, in the order the user fixes it; `null` = ready. */
export function soundBlocker({ catalogLoaded, variant, packInstalled, unavailableReason, licenceAccepted }: SoundReadinessInput): SoundBlocker {
  if (!catalogLoaded || !variant) return "loading";
  if (unavailableReason) return "unsupported";
  if (variant.licence?.gated && !licenceAccepted && !variant.availableLocally) return "licence";
  if (!variant.availableLocally) return variant.textEncoderReady === false && variant.weightsSource ? "textEncoder" : "download";
  if (!packInstalled) return "pack";
  return null;
}

// ---------------------------------------------------------------------------
// Run state
// ---------------------------------------------------------------------------

export interface SoundRunState {
  running: boolean;
  startedAt: number | null;
  cancelling: boolean;
  error: MusicErrorInfo | null;
  results: MusicResult[];
  lastForm: SoundForm | null;
}

export const INITIAL_SOUND_RUN: SoundRunState = { running: false, startedAt: null, cancelling: false, error: null, results: [], lastForm: null };

export type SoundRunAction =
  | { type: "start"; at: number; form: SoundForm }
  | { type: "cancelRequested" }
  | { type: "succeeded"; results: MusicResult[] }
  | { type: "failed"; message: string; status: number | null; copy?: MusicWeightCopyInfo | null }
  | { type: "saved"; result: MusicResult }
  | { type: "dismiss" }
  | { type: "forget"; ids: string[] };

export const MAX_SOUND_RESULTS = 12;

export function soundRunReducer(state: SoundRunState, action: SoundRunAction): SoundRunState {
  switch (action.type) {
    case "start":
      return state.running ? state : { ...state, running: true, startedAt: action.at, cancelling: false, error: null, lastForm: action.form };
    case "cancelRequested":
      return state.running ? { ...state, cancelling: true } : state;
    case "succeeded":
      if (!state.running) return state;
      return { ...state, running: false, startedAt: null, cancelling: false, results: [...action.results, ...state.results].slice(0, MAX_SOUND_RESULTS) };
    case "failed":
      if (!state.running) return state;
      return { ...state, running: false, startedAt: null, cancelling: false, error: classifyMusicError(action.message, action.status, action.copy ?? null) };
    case "saved":
      return { ...state, results: [action.result, ...state.results].slice(0, MAX_SOUND_RESULTS) };
    case "dismiss":
      return state.running ? state : { ...state, error: null };
    case "forget":
      return { ...state, results: state.results.filter((result) => !action.ids.includes(result.item.id)) };
    default:
      return state;
  }
}
