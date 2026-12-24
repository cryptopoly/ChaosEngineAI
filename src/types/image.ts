import type { ModelFit } from "./models";
import type { RecommendedSettings } from "./recommendations";
import type { EstimateRef } from "../utils/timeEstimate";

export type ImageGalleryRuntimeFilter = "all" | "diffusers" | "placeholder" | "warning";
export type ImageGalleryOrientationFilter = "all" | "square" | "portrait" | "landscape";
export type ImageGallerySort = "newest" | "oldest";
export type ImageDiscoverTaskFilter = "all" | "txt2img" | "img2img" | "inpaint";
export type ImageDiscoverAccessFilter = "all" | "open" | "gated";
/** Discover sort axis. ``release`` = most recently released first (prefers
 * the curated releaseDate, falls back to HF createdAt). ``size`` and ``ram``
 * sort largest first using the same metadata that powers the row labels.
 * ``likes`` = HF stars/hearts desc. ``downloads`` = HF downloads desc.
 * Row views also use name/provider/tasks/status for table headers.
 * Variants without the relevant metadata sort to the bottom. */
export type DiscoverSort =
  | "name"
  | "provider"
  | "tasks"
  | "release"
  | "size"
  | "ram"
  | "likes"
  | "downloads"
  | "status";

export type ImageModelTask = "txt2img" | "img2img" | "inpaint";
export type ImageQualityPreset = "fast" | "balanced" | "quality";
export type ImageSamplerId =
  | "default"
  | "dpmpp_2m"
  | "dpmpp_2m_karras"
  | "dpmpp_sde"
  | "euler"
  | "euler_a"
  | "ddim"
  | "unipc"
  // FU-020: Align Your Steps schedules. Wins meaningful detail at
  // 7-10 step counts on SD1.5 / SDXL where Karras / Euler look soft.
  // Flow-match families (FLUX, SD3, Qwen, Sana, HiDream) keep the
  // sampler dropdown hidden — backend ignores the flag for them.
  | "ays_dpmpp_2m_sd15"
  | "ays_dpmpp_2m_sdxl";

// FU-015 + TeaCache. UI-facing strategy id surface — must match the
// keys of ``cache_compression`` in the backend. Default ``"none"`` keeps
// the stock pipeline; ``"fbcache"`` is the cross-platform recommendation
// for DiT pipelines (FLUX, SD3, Wan, Hunyuan, LTX, CogVideoX, Mochi).
// ``"taylorseer"`` + ``"pab"`` added 2026-05-16 (FU-026 follow-up) — both
// land via diffusers 0.38 native ``enable_cache`` config, generic across
// DiTs. ``"magcache"`` + ``"fastercache"`` remain backend-only (CLI / API)
// until calibration UX exists / a clear differentiator over FBCache lands.
export type ImageCacheStrategyId =
  | "none"
  | "fbcache"
  | "teacache"
  | "taylorseer"
  | "pab";

export interface ImageModelVariant {
  /** The licence of the weights (D0135): name, link, commercial use, gated. Hugging Face's own field is `license`. */
  licence?: import("../components/LicenceChip").ModelLicence;
  id: string;
  familyId: string;
  name: string;
  provider: string;
  repo: string;
  /** Nunchaku SVDQuant pack; the variant downloads under this repo (see ``imageDownloadRepo``). */
  nunchakuRepo?: string | null;
  ggufRepo?: string | null;
  ggufFile?: string | null;
  /** The file that is this row's alone where its repo holds the files of several rows (FLUX 3 Klein, 8-bit and 4-bit): it is
   * downloaded, shown and deleted by itself. Null when the repo is one download. */
  ownFile?: string | null;
  /** ``mflux`` or ``sdcpp`` for variants that run outside the diffusers
   * pipeline; absent for diffusers. */
  engine?: string | null;
  /** What stable-diffusion.cpp computes on here (``mps``, ``cuda``, ``vulkan``, ``cpu``), on the rows that run on it. */
  engineDevice?: string | null;
  /** False when the variant's engine has no guidance / negative-prompt input; the Studio hides it. */
  acceptsGuidance?: boolean;
  /** The steps and guidance the model's authors ask for: what the Studio starts from when the row is picked (FU-472). */
  defaultSteps?: number | null;
  cfgOverride?: number | null;
  /** The quality presets of the row, from its own count; and whether its engine sets steps and guidance itself (M4). */
  stepPresets?: import("../utils/stepPresets").StepPresets | null;
  fixedSteps?: boolean;
  /** Reference images the variant takes (0 = none). 1 = a start image with a strength; more = edit / re-draw. */
  maxReferenceImages?: number;
  acceptsNegativePrompt?: boolean;
  /** Other catalog variants that use the same download (see Video). */
  sharedRepoSiblings?: number | null;
  sharedRepoSiblingIds?: string[];
  sharedRepoKey?: string | null;
  link: string;
  /** The catalogue's runtime string. The platform gate reads it; show ``runtimeLabel`` instead (FU-476). */
  runtime: string;
  /** The runtime name to show ("diffusers" for the rows whose ``runtime`` reads "Stub diffusion pipeline"). */
  runtimeLabel?: string | null;
  styleTags: string[];
  taskSupport: ImageModelTask[];
  sizeGb: number;
  /** What its download fetches, every part together (decimal GB): the figure beside a download. ``sizeGb`` is mostly
   * the weights in memory. None on a row that comes from the Hub's list. */
  downloadGb?: number | null;
  /** Resident peak memory at runtime. Useful when on-disk / quantized
   * transformer size materially understates the full pipeline footprint
   * (for example FLUX GGUF: GGUF covers the transformer only, while T5/CLIP,
   * VAE, and runtime buffers still dominate the Python process). */
  runtimeFootprintGb?: number;
  runtimeFootprintMpsGb?: number;
  runtimeFootprintCudaGb?: number;
  runtimeFootprintCpuGb?: number;
  recommendedResolution: string;
  note: string;
  availableLocally: boolean;
  hasLocalData?: boolean;
  estimatedGenerationSeconds: number | null;
  /** FU-165: the settings the catalog time was measured at; the Studio scales the time from it. */
  estimateRef?: EstimateRef | null;
  downloads?: number | null;
  likes?: number | null;
  downloadsLabel?: string | null;
  likesLabel?: string | null;
  lastModified?: string | null;
  updatedLabel?: string | null;
  license?: string | null;
  gated?: boolean;
  pipelineTag?: string | null;
  repoSizeBytes?: number | null;
  repoSizeGb?: number | null;
  coreWeightsBytes?: number | null;
  coreWeightsGb?: number | null;
  onDiskBytes?: number | null;
  onDiskGb?: number | null;
  metadataWarning?: string | null;
  source?: "curated" | "latest" | "experimental";
  /** True for tracked-latest seeds whose repo isn't in
   * ``IMAGE_MODEL_FAMILIES`` — i.e. there's no Studio launchable variant
   * for it. The Discover tab surfaces this as a "Watching upstream" badge
   * + disabled download CTA so users don't download weights that can't
   * be used in Studio. Filed under FU-061. */
  trackedOnly?: boolean;
  familyName?: string | null;
  /** Absolute path to the local HF snapshot, when something is on disk. */
  localPath?: string | null;
  releaseDate?: string | null;
  createdAt?: string | null;
  releaseLabel?: string | null;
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
  /** Smallest edge the model renders cleanly at (the backend raises smaller sizes). */
  minSide?: number | null;
}

export interface ImageModelFamily {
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
  variants: ImageModelVariant[];
}

export interface ImageCatalogResponse {
  families: ImageModelFamily[];
  latest: ImageModelVariant[];
}

export interface ImageOutputArtifact {
  artifactId: string;
  modelId: string;
  modelName: string;
  prompt: string;
  negativePrompt?: string | null;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed: number;
  createdAt: string;
  durationSeconds: number;
  /** Where the picture is, not the picture: show it with `OutputImage`, which signs in and fetches it. */
  previewUrl: string;
  imagePath?: string | null;
  metadataPath?: string | null;
  runtimeLabel?: string | null;
  runtimeNote?: string | null;
  qualityPreset?: ImageQualityPreset | null;
  draftMode?: boolean | null;
  /** The pictures it was made from, and how closely the first was followed (a model that takes one). */
  referenceImagePaths?: string[] | null;
  imageStrength?: number | null;
  /** Set on an upscaled picture: how much larger, and what it was made from. */
  upscale?: ImageUpscaleInfo | null;
  /** Set when a Storyboard batch made it: the project and shot it belongs to. */
  projectId?: string | null;
  projectName?: string | null;
  shotId?: string | null;
}

export interface ImageUpscaleInfo {
  scale: number;
  sourceWidth: number;
  sourceHeight: number;
  sourceName: string;
  sourceArtifactId?: string | null;
  sourceModelName?: string | null;
}

/** GET /api/images/upscale: the upscaler model and whether it can run here. */
export interface ImageUpscaleStatus {
  model: {
    id: string;
    name: string;
    provider: string;
    repo: string;
    link: string;
    licence?: import("../components/LicenceChip").ModelLicence;
    scales: number[];
    sizeGb: number;
  };
  installed: boolean;
  engineAvailable: boolean;
  engineReason?: string | null;
  engineMissing?: import("./advice").EngineMissing | null;
  maxOutputPixels: number;
  maxOutputSide: number;
}

/** One picture: a saved one by its id, or a file by its path. */
export interface ImageUpscalePayload {
  artifactId?: string;
  path?: string;
  scale: number;
  /** The page's own id of this run; Cancel names it. */
  runId?: string;
}

export interface ImageGenerationPayload {
  modelId: string;
  prompt: string;
  negativePrompt?: string;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed?: number | null;
  batchSize?: number;
  /** Absolute paths of reference images; only for variants with ``maxReferenceImages`` > 0. */
  referenceImagePaths?: string[];
  /** Single start image only: higher stays closer to it. */
  imageStrength?: number;
  qualityPreset?: ImageQualityPreset;
  draftMode?: boolean;
  sampler?: ImageSamplerId | null;
  /** FU-015: diffusion cache strategy id ("fbcache" / "teacache" /
   * unset / "none"). Reserved id "none" maps to no header on the
   * payload — the backend treats missing/empty/"none" identically. */
  cacheStrategy?: ImageCacheStrategyId | null;
  /** Threshold knob for caching strategies. Lower = stricter
   * (less speedup, less quality drift). Default unset → strategy
   * default (FBCache 0.12, TeaCache 0.4). */
  cacheRelL1Thresh?: number | null;
  /** FU-021: opt-in CFG decay schedule for flow-match image models
   * (FLUX, SD3, Qwen, Sana, HiDream). Default off — image users
   * typically want consistent CFG. Backend gates non-flow-match
   * repos automatically. */
  cfgDecay?: boolean;
  /** FU-018: TAESD preview-decode VAE swap. Preview-only quality
   * knob — when on, the engine swaps ``pipeline.vae`` for the
   * matching tiny VAE for the duration of the run. Default off. */
  previewVae?: boolean;
  /** FU-024: FP8 layerwise casting (CUDA SM 8.9+ Ada/Hopper/Blackwell).
   * Halves transformer VRAM. No-op on non-CUDA / pre-Ada GPUs. */
  fp8LayerwiseCasting?: boolean;
  /** The person's "Run anyway" for this one run: the backend's memory estimate then does not stop it. */
  runAnyway?: boolean;
  /** The page's own id of this run; Cancel names it. */
  runId?: string;
}

export interface ImageRuntimeStatus {
  activeEngine: string;
  realGenerationAvailable: boolean;
  message: string;
  // Actual device bound to the currently-loaded model (null when nothing
  // is loaded). Populated by ``_detect_device`` after torch import.
  device?: string | null;
  // Best-effort prediction of what the device will be on the next
  // Generate click, computed without importing torch. Useful for
  // surfacing "will use CUDA" BEFORE the user clicks generate.
  expectedDevice?: string | null;
  pythonExecutable?: string | null;
  missingDependencies?: string[];
  loadedModelRepo?: string | null;
  /** Total memory available to the inference device, in GB. Feeds the
   * image-safety heuristic (``assessImageGenerationSafety``) so large
   * models are flagged before a user clicks Generate on a tight machine.
   * Parallel to ``VideoRuntimeStatus.deviceMemoryGb`` — same semantics. */
  deviceMemoryGb?: number | null;
  /** Mirror of ``VideoRuntimeStatus.torchInstallWarning`` -- one-line
   * warning when the torch wheel doesn't match the host accelerator. */
  torchInstallWarning?: string | null;
}

export interface ImageGenerationResponse {
  artifacts: ImageOutputArtifact[];
  runtime?: ImageRuntimeStatus;
}
