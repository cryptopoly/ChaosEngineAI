/**
 * Music payloads: the catalog, the runtime and install state, the estimate, progress, results and the
 * Music Library. Shapes follow `backend_service/routes/music.py`, `routes/music_library.py` and
 * `catalog/music_models.py`; an older or newer backend may send less, so readers treat most fields as
 * optional.
 */

import type { ModelFit } from "./models";
import type { GenerationProgressSnapshot } from "./progress";

export type MusicMakes = "songs" | "instrumental" | "sfx" | "loops";
export type MusicCommercial = "yes" | "limited" | "no";

export interface MusicLicence {
  id: string;
  name: string;
  commercial: MusicCommercial;
  gated: boolean;
  summaryLines?: string[];
  url?: string;
  /** A line the licence asks you to show where the sounds are shared ("Powered by Stability AI"). */
  attribution?: string;
  /** Where the attribution line must link to (ACE Music asks for a link to its site). */
  attributionUrl?: string;
  /** The terms are accepted in the app before the download; nothing has to be accepted on Hugging Face. */
  acceptInApp?: boolean;
  /** Yearly revenue (US$) above which the free commercial licence ends. */
  revenueCapUsd?: number;
  note?: string;
}

export interface MusicEstimates {
  basis: "measured" | "estimated";
  measuredOn?: string;
  wallSecondsAt?: Array<[number, number]>;
  /** The model works on its whole window whatever length is asked, so every clip costs the same. */
  fixedWindow?: boolean;
  secondsPer10sAudio?: number;
  coldStartSeconds?: number;
  peakGb?: number | null;
  idleGb?: number | null;
  diskGb?: number | null;
  outputMbPerMinute?: number | null;
}

/** Sound rows: the steps the person may choose, a few presets and a free number from `min` to `max`. */
export interface MusicStepsOptions {
  min: number;
  max: number;
  presets: number[];
}

export interface MusicDefaultSettings {
  seconds?: number;
  variations?: number;
  steps?: number;
  format?: string;
  sampleRate?: number;
  channels?: number;
  [key: string]: unknown;
}

export interface MusicModelVariant {
  id: string;
  /** `sound` rows (Stable Audio Open) make short effects and loops in the Studio's Sounds mode. */
  kind?: "music" | "sound";
  /** Which pack runs it: the music pack by default, the sounds pack, or ACE Music's own. */
  pack?: "music" | "sound" | "acemusic";
  /** The most characters the description and the lyrics may have together. */
  textMax?: number;
  familyId: string;
  familyName?: string;
  name: string;
  provider: string;
  repo: string;
  revision?: string;
  link: string;
  engine: string;
  /** The engine's own model name; the runtime reports it as `loadedModel`. */
  engineModel?: string;
  runtime?: string;
  makes: MusicMakes[];
  platforms: string[];
  taskSupport?: string[];
  sizeGb: number;
  sizeNote?: string;
  requires?: string[];
  large?: boolean;
  minMemoryGb?: number | null;
  maxSeconds: number;
  minSeconds: number;
  licence: MusicLicence;
  estimates: MusicEstimates;
  defaultSettings: MusicDefaultSettings;
  /** Sound rows only: the allowed steps. Absent = steps are not a setting. */
  stepsOptions?: MusicStepsOptions;
  note?: string;
  // Added by the backend per variant.
  weightsSource?: "checkpoints" | "hf-cache" | null;
  availableLocally?: boolean;
  missingRequires?: string[];
  packInstalled?: boolean;
  textEncoderReady?: boolean;
  ready?: boolean;
  fit?: ModelFit;
  /** The jobs this row is the recommended (or the much faster) pick for on this computer. */
  advice?: import("./advice").ModelAdvicePick[];
}

export interface MusicModelFamily {
  id: string;
  kind?: "music" | "sound";
  name: string;
  provider: string;
  headline?: string;
  summary?: string;
  badges?: string[];
  defaultVariantId: string;
  bestFitVariantId?: string | null;
  variants: MusicModelVariant[];
}

export interface MusicCatalogResponse {
  families: MusicModelFamily[];
}

export interface MusicInstallJob {
  phase: string;
  phaseLabel: string;
  phaseIndex: number;
  phaseTotal: number;
  percent: number;
  message: string;
  error: string | null;
  log: string[];
  startedAt: number;
  finishedAt: number;
  running: boolean;
}

/** The facts in a 409 that needs the weight files copied (D-100); the message is the usual plain sentence. */
export interface MusicWeightCopyInfo {
  needsCopy: true;
  fileCount: number;
  totalBytes: number;
  source: string;
  target: string;
  sourceDrive: string;
  targetDrive: string;
  /** Only on Windows can Developer Mode allow the link (B0494); elsewhere the file system has none. */
  developerModeHelps?: boolean;
}

/** The "Copy now" job (`/api/music/weights/copy/status`). */
export interface MusicWeightCopyStatus {
  phase: "idle" | "running" | "done" | "error" | "cancelled";
  running: boolean;
  bytesDone: number;
  totalBytes: number;
  fileCount: number;
  filesDone: number;
  currentFile: string;
  error: string | null;
  etaSeconds: number | null;
}

export interface MusicSettings {
  idleUnloadMinutes: number;
  /** A folder every finished track is also copied into, named by its title; "" = the Library only. */
  outputDirectory?: string;
}

/** A second pack and its worker (the sounds pack, or ACE Music), reported next to the music ones. */
export interface MusicSoundRuntime {
  lane: string;
  unavailableReason: string | null;
  /** A translation key for the reason (``music.unsupportedPlatform``); the reason text is the English fallback. */
  unavailableCode?: string | null;
  installed: boolean;
  engine: string;
  workerRunning: boolean;
  loadedModel: string | null;
  install: MusicInstallJob;
}

export interface MusicRuntimeStatus {
  sound?: MusicSoundRuntime;
  /** ACE Music's pack and service; absent from an older backend. */
  acemusic?: MusicSoundRuntime;
  lane: string;
  unavailableReason: string | null;
  /** A translation key for the reason (``music.unsupportedPlatform``); the reason text is the English fallback. */
  unavailableCode?: string | null;
  installed: boolean;
  engine: string;
  engineVersion?: string;
  workerRunning: boolean;
  loadedModel: string | null;
  busy?: boolean | null;
  footprintGb?: number | null;
  idleUnloadMinutes: number;
  embedTag: boolean;
  libraryDir: string;
  settings: MusicSettings;
  install: MusicInstallJob;
}

export interface MusicRunEstimate {
  model: string;
  seconds: number;
  coldStartSeconds: number;
  warm: boolean;
  peakGb: number | null;
  idleGb: number | null;
  writesMb: number | null;
  modelDiskGb: number | null;
  basis: "measured" | "estimated";
  /** Set when the time was scaled from the measured run (a non-default step count). */
  basisNote?: string | null;
  steps?: number | null;
  measuredOn?: string | null;
  /** ``mlx`` or ``cuda``: the computer the time is for. */
  lane?: string;
}

export interface MusicQueueTicket {
  id: string;
  kind: string;
  source: string;
  label: string;
  queuedAt?: number;
  startedAt?: number | null;
}

export interface MusicQueueSnapshot {
  running: MusicQueueTicket | null;
  waiting: MusicQueueTicket[];
}

export interface MusicEstimateResponse {
  estimate: MusicRunEstimate;
  fit: ModelFit | null;
  totalGb: number;
  queue: MusicQueueSnapshot;
}

/** The music progress route answers with the shared snapshot shape (`kind: "music"`, phases load, encode, compose, decode, save). */
export type MusicProgressSnapshot = GenerationProgressSnapshot;

export interface MusicGeneratePayload {
  modelId?: string | null;
  caption: string;
  lyrics?: string;
  instrumental?: boolean;
  seconds: number;
  variations?: 1 | 2 | 4;
  bpm?: number | null;
  key?: string | null;
  seed?: number | null;
  title?: string | null;
  /** The page's own id for this run, for Cancel and the progress. */
  runId?: string;
}

export interface MusicSoundPayload {
  modelId?: string | null;
  caption: string;
  seconds: number;
  loop?: boolean;
  variations?: 1 | 2 | 4;
  seed?: number | null;
  /** Diffusion steps; left out = the model's default. */
  steps?: number | null;
  title?: string | null;
  /** The page's own id for this run, for Cancel and the progress. */
  runId?: string;
}

export interface MusicLibraryItem {
  id: string;
  kind: "track" | "sound";
  /** Sounds only: made as a seamless loop. */
  loop?: boolean;
  /** Sounds only: the licence and attribution line of the model that made it. */
  licence?: string;
  title: string;
  caption: string;
  lyrics: string;
  tags: string[];
  createdAt: number;
  updatedAt: number;
  audio: string;
  model?: string;
  modelName?: string;
  seed?: number;
  /** Sounds only: the diffusion steps it was made with. */
  steps?: number;
  durationS?: number;
  sampleRate?: number;
  bpm?: number | null;
  key?: string | null;
  instrumental?: boolean;
  variation?: number;
  jobSeconds?: number;
  /** Who asked for it: the Studio ("ui"), a film or an agent. */
  source?: string;
  sizeBytes?: number;
  tagged?: boolean;
  /** The Storyboard project it was made for (set by the backend, absent otherwise). */
  projectId?: string | null;
  projectName?: string | null;
  /** The copy named by the title in the chosen folder (absent when no folder was chosen). */
  exportPath?: string;
  /** Why that copy could not be made. */
  exportError?: string;
}

export interface MusicGenerateResponse {
  items: MusicLibraryItem[];
  seed: number;
  jobId: string;
  model: string;
  seconds: number | null;
  timings?: Record<string, number>;
  peakFootprintGb?: number | null;
}

export interface MusicLibraryListResponse {
  items: MusicLibraryItem[];
  count: number;
  diskBytes: number;
  /** Absent from an older backend. */
  unsaved?: MusicUnsavedItem[];
}

/** A finished track or sound the library could not take. The backend keeps its audio until it is saved or deleted. */
export interface MusicUnsavedItem extends MusicLibraryItem {
  saveError: { code: "disk-full" | "not-writable" | "other"; text: string };
}

/** One finished track in the Studio's session list. */
export interface MusicResult {
  item: MusicLibraryItem;
  /** Wall seconds of the whole run (all variations). */
  jobSeconds: number | null;
  seed: number;
}
