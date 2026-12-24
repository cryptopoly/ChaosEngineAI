import type { ModelFit } from "./models";
import type { RecommendedSettings } from "./recommendations";
import type { EstimateRef } from "../utils/timeEstimate";

export type VideoDiscoverTaskFilter = "all" | "txt2video" | "img2video" | "video2video";

// 2026-05-16 (FU-026 follow-up): taylorseer + pab exposed in the UI
// alongside the original fbcache + teacache. magcache + fastercache
// stay backend-only (CLI / API) until calibration / differentiation
// stories land.
export type VideoCacheStrategyId =
  | "none"
  | "fbcache"
  | "teacache"
  | "taylorseer"
  | "pab";

export type VideoModelTask = "txt2video" | "img2video" | "video2video";

export interface VideoModelVariant {
  /** The licence of the weights (D0135); a territory-limited row (D-76) also shows once the user confirmed the statement. */
  licence?: import("../components/LicenceChip").ModelLicence;
  /** Key of the licence statement the row needs (``minimax-h3``); hidden from the catalog until confirmed. */
  territoryGate?: string;
  /** True when the clip can start on a picture: LTX-2 (ltx-2-mlx) and Wan 2.2 TI2V-5B (diffusers). */
  acceptsImageInput?: boolean;
  /** True when it can also end on a picture (LTX-2); Wan 2.2 TI2V-5B follows only the start picture. */
  acceptsEndImage?: boolean;
  /** True for a distilled model that runs its own fixed schedule (LTX-2 on MLX or diffusers): steps, guidance and negative prompt do not apply. */
  fixedSampler?: boolean;
  /** Set on rows that can lip-sync a start still to a vocal, with the measured figures the estimate uses (FU-372). */
  lipSync?: import("../features/video/lipSyncLogic").LipSyncBlock | null;
  /** The steps and guidance the model's authors ask for: what the Studio starts from. */
  defaultSteps?: number | null;
  cfgOverride?: number | null;
  /** The quality presets of the row, from its own count; and whether its engine sets steps and guidance itself (M4). */
  stepPresets?: import("../utils/stepPresets").StepPresets | null;
  fixedSteps?: boolean;
  /** False when the engine reads the model in each clip's own run: there is nothing to load before that. */
  canPreload?: boolean;
  /** The steps its size and length go in: sides are multiples of ``sizeStep``, frames ``frameStep`` x k + ``frameOffset``. */
  sizeStep?: number;
  frameStep?: number;
  frameOffset?: number;
  id: string;
  familyId: string;
  name: string;
  provider: string;
  repo: string;
  ggufRepo?: string | null;
  ggufFile?: string | null;
  textEncoderRepo?: string | null;
  /** ``sdcpp`` for a row that runs on stable-diffusion.cpp, and what that computes on here. */
  engine?: string | null;
  engineDevice?: string | null;
  link: string;
  runtime: string;
  styleTags: string[];
  taskSupport: VideoModelTask[];
  sizeGb: number;
  /** What its download fetches, every part together (decimal GB): the figure beside a download. ``sizeGb`` is mostly
   * the weights in memory. None on a row that comes from the Hub's list. */
  downloadGb?: number | null;
  /** Resident peak memory at runtime (transformer + text encoder + VAE
   * during the heaviest phase, typically text encoding). When present, the
   * safety estimator uses this instead of multiplying ``sizeGb`` by a fudge
   * factor — disk size routinely overstates resident because of duplicate
   * sharded safetensors and tokenizer caches. ``undefined`` falls back to
   * the legacy ``sizeGb × 1.4`` heuristic. */
  runtimeFootprintGb?: number;
  runtimeFootprintMpsGb?: number;
  runtimeFootprintCudaGb?: number;
  runtimeFootprintCpuGb?: number;
  /** Beside an NVIDIA card: what the computer's own memory holds while the model loads through it. */
  loadMemoryGb?: number | null;
  /** The same where the model's parts take turns on the card. */
  loadMemoryInPartsGb?: number | null;
  recommendedResolution: string;
  defaultDurationSeconds: number;
  note: string;
  availableLocally: boolean;
  hasLocalData?: boolean;
  localDataRepos?: string[];
  primaryLocalRepo?: string | null;
  localStatusReason?: string | null;
  estimatedGenerationSeconds: number | null;
  /** FU-165: the settings the catalog time was measured at; the Studio scales the time from it. */
  estimateRef?: EstimateRef | null;
  onDiskBytes?: number | null;
  onDiskGb?: number | null;
  /** FU-054: per-file size for GGUF-pinned variants. ``onDiskBytes`` is the
   * shared repo dir total; ``ggufFileBytes`` is just this quant's
   * ``ggufFile``. Three Q4/Q6/Q8 rows of the same repo each see the same
   * ``onDiskBytes`` but distinct ``ggufFileBytes``. */
  ggufFileBytes?: number | null;
  ggufFileGb?: number | null;
  /** FU-054: count of other catalog variants that resolve to the same
   * on-disk repo. ``> 0`` means deleting this variant's snapshot dir would
   * also affect siblings — power the "shares storage" badge + scope the
   * delete confirmation. */
  sharedRepoSiblings?: number | null;
  sharedRepoSiblingIds?: string[];
  sharedRepoKey?: string | null;
  familyName?: string | null;
  /** Absolute path to the local HF snapshot, when something is on disk. */
  localPath?: string | null;
  releaseDate?: string | null;
  releaseLabel?: string | null;
  /** Live Hugging Face metadata fetched by the backend in parallel when the
   * catalog loads. All optional — repos whose fetch times out at probe time
   * render without these fields rather than blocking the page. */
  downloads?: number | null;
  likes?: number | null;
  downloadsLabel?: string | null;
  likesLabel?: string | null;
  lastModified?: string | null;
  updatedLabel?: string | null;
  createdAt?: string | null;
  pipelineTag?: string | null;
  license?: string | null;
  /** Total HF repo size summed from all siblings — the worst-case download
   * if allow_patterns doesn't filter out auxiliary checkpoints. Bigger than
   * ``coreWeightsBytes`` when the repo ships legacy / non-diffusers blobs
   * alongside the diffusers tree. */
  repoSizeBytes?: number | null;
  repoSizeGb?: number | null;
  /** Size of just the model weight files (safetensors / bin / gguf).
   * Closer to what the diffusers allow-pattern download actually pulls. */
  coreWeightsBytes?: number | null;
  coreWeightsGb?: number | null;
  /** Optional Fast-preview swap target. When set, the Studio shows a
   * Fast preview toggle that submits this sibling's variant id instead
   * — typically pointing a "dev" variant at its "distilled" sibling so
   * the same prompt + seed renders in a fraction of the time. */
  fastPreviewSiblingId?: string | null;
  /** D-44: one entry per kind of machine the row is slow on (catalog field). The UI shows a note only when this machine matches an entry. */
  slowOn?: VideoSlowOn[] | null;
  fit?: ModelFit;
  /** What pictures the model takes on its engine here; the Studios' one-line answer comes from this. */
  pictureInput?: import("./advice").PictureInput;
  /** The jobs this row is the recommended (or the much faster) pick for on this computer. */
  advice?: import("./advice").ModelAdvicePick[];
  /** Set while the program this row runs on is not installed (M1). */
  engineMissing?: import("./advice").EngineMissing | null;
  /** Settings that work best for this model on this machine (Studio panel). */
  recommendedSettings?: RecommendedSettings | null;
  /** Largest allowed edge in px for this model; the Studio inputs clamp to it (default 4096). */
  maxSide?: number;
  /** Largest allowed width x height; a larger request is reduced (see the run's note). */
  maxPixels?: number;
  /** Edge the model was trained at. */
  nativeSide?: number;
  /** Frame rate the model is trained or documented for (catalog); absent when no card states one. */
  nativeFps?: number;
  /** Smallest edge the model renders cleanly at (the backend raises smaller sizes). */
  minSide?: number | null;
}

export interface VideoSlowOn {
  /** Kind of machine this entry is about: "apple-mps", "cpu-only" or "cuda". */
  platform: string;
  basis: "measured" | "expected";
  /** Reason key: "pytorch-apple-gpu", "bf16-full-size" or "no-gpu-cpu". */
  reason?: string | null;
  /** Measured wall time; absent when ``basis`` is "expected". */
  seconds?: number | null;
  /** Where and when it was timed, e.g. "M4 Max, 64 GB" and "2026-10-21". */
  measuredOn?: string | null;
  measuredDate?: string | null;
  size?: string | null;
  frames?: number | null;
  /** Faster catalog row to point at. */
  alternativeId?: string | null;
}

export interface VideoModelFamily {
  id: string;
  name: string;
  provider: string;
  headline: string;
  summary: string;
  updatedLabel: string;
  badges: string[];
  defaultVariantId: string;
  /** Newest release in the family that fits this machine comfortably; ``null`` when none does. */
  bestFitVariantId?: string | null;
  variants: VideoModelVariant[];
}

export interface VideoCatalogResponse {
  families: VideoModelFamily[];
  latest: VideoModelVariant[];
  /** Released territory-limited model keys for video (D-76); the rows themselves appear only after confirmation. */
  territoryLimited?: string[];
}

export interface VideoRuntimeStatus {
  activeEngine: string;
  realGenerationAvailable: boolean;
  message: string;
  device?: string | null;
  /** Predicted device for the next Generate click, computed without
   * importing torch. Lets the UI show "Device: cuda (expected)" before
   * any model has been loaded. Mirrors ImageRuntimeStatus.expectedDevice. */
  expectedDevice?: string | null;
  pythonExecutable?: string | null;
  missingDependencies?: string[];
  loadedModelRepo?: string | null;
  /** Total device memory in GB — used by the video-gen safety heuristic to
   * scale attention-budget thresholds per hardware capability. Nullable
   * because detection can fail (unsupported platform, nvidia-smi absent on a
   * non-CUDA Linux box, etc.); consumers treat null as "stay conservative". */
  deviceMemoryGb?: number | null;
  /** One-line warning when the installed torch wheel doesn't match the host
   * accelerator (e.g. +cpu wheel on a CUDA host -- generation silently
   * falls back to CPU). Computed without importing torch by reading the
   * dist-info METADATA. Frontend renders this as a loud red chip in the
   * Studio so users don't see "Real engine ready" while their NVIDIA GPU
   * sits idle. ``null`` when everything looks fine. */
  torchInstallWarning?: string | null;
}

export interface VideoOutputArtifact {
  artifactId: string;
  modelId: string;
  modelName: string;
  prompt: string;
  negativePrompt?: string | null;
  width: number;
  height: number;
  numFrames: number;
  fps: number;
  steps: number;
  guidance: number;
  seed: number;
  createdAt: string;
  durationSeconds: number;
  clipDurationSeconds: number;
  videoPath?: string | null;
  metadataPath?: string | null;
  videoMimeType?: string | null;
  videoExtension?: string | null;
  runtimeLabel?: string | null;
  runtimeNote?: string | null;
  /** The pictures it starts and ends on. */
  startImagePath?: string | null;
  endImagePath?: string | null;
  /** True when the mp4 has an audio track (LTX-2 clips); older backends omit it. */
  hasAudio?: boolean;
  /** Set when a Storyboard batch made it: the project and shot it belongs to. */
  projectId?: string | null;
  projectName?: string | null;
  shotId?: string | null;
  /** Lip sync: the vocal the mouth follows, and every take when several were made (D-110). */
  audioPath?: string | null;
  lipSyncTakes?: Array<{ take: number; artifactId: string; seed: number; kept: boolean; seconds?: number; score?: { score: number; usable: boolean } | null }> | null;
  /** What the lip-sync run was asked for. The start is null for a clip saved before these were kept, the takes for the default. */
  audioStartSeconds?: number | null;
  lipSyncSinging?: boolean;
  lipSyncTakesAsked?: number | null;
}

export interface VideoGenerationPayload {
  /** Absolute image paths; only for variants with ``acceptsImageInput``. */
  startImagePath?: string;
  endImagePath?: string;
  /** The person's "Run anyway" for this one run: the backend's memory estimate then does not stop it. */
  runAnyway?: boolean;
  /** The page's own id of this run; Cancel names it. */
  runId?: string;
  modelId: string;
  prompt: string;
  negativePrompt?: string;
  width: number;
  height: number;
  numFrames: number;
  fps: number;
  steps: number;
  guidance: number;
  seed?: number | null;
  useNf4?: boolean;
  enableLtxRefiner?: boolean;
  cfgDecay?: boolean;
  stgScale?: number;
  /** FU-018: TAESD/TAEHV preview-decode VAE swap. Preview-only
   * quality knob; default off (video users typically want full
   * fidelity). */
  previewVae?: boolean;
  /** FU-024: FP8 layerwise casting (CUDA SM 8.9+ Ada/Hopper/Blackwell).
   * Halves transformer VRAM. No-op on Apple Silicon / CPU / pre-Ada. */
  fp8LayerwiseCasting?: boolean;
  /** FU-015: cache strategy id ("fbcache" / "teacache" / "none"). */
  cacheStrategy?: VideoCacheStrategyId | null;
  /** Optional caching threshold override; null uses strategy default. */
  cacheRelL1Thresh?: number | null;
  /** Lip sync (FU-372): a WAV or FLAC the mouth follows, from `audioStartSeconds`; needs a start image. */
  audioPath?: string;
  audioStartSeconds?: number;
  lipSyncSinging?: boolean;
  /** 1 to 4 takes; omitted = 3 for a sung vocal, 1 for speech (D-110). */
  lipSyncTakes?: number;
}

export interface VideoGenerationResponse {
  artifact: VideoOutputArtifact;
  outputs: VideoOutputArtifact[];
  runtime?: VideoRuntimeStatus;
}
