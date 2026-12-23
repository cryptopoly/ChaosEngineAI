import i18next from "i18next";
import { fitReason, judgeByFit, usableFit, type MemoryFit } from "./fitMemory";
import { openingModel } from "./openingModel";
import type { VideoModelFamily, VideoModelVariant, VideoRuntimeStatus } from "../types";
import type { VideoDiscoverTaskFilter } from "../types/video";

export function flattenVideoVariants(families: VideoModelFamily[]): VideoModelVariant[] {
  return families.flatMap((family) => family.variants);
}

export function defaultVideoVariantForFamily(family?: VideoModelFamily | null): VideoModelVariant | null {
  if (!family) return null;
  return family.variants.find((variant) => variant.id === family.defaultVariantId) ?? family.variants[0] ?? null;
}

/** Whether clips can be made with this row now: it is installed and what it runs on is here. The one place that says so. */
export function videoVariantUsable(variant: VideoModelVariant | null | undefined): boolean {
  return variant?.availableLocally === true && !variant.engineMissing;
}

/** The row Video Studio opens on (see ``openingModel``), else the first family's default. */
export function defaultVideoVariantFor(families: VideoModelFamily[]): VideoModelVariant | null {
  return openingModel(flattenVideoVariants(families), ["clip-from-words", "clip-from-picture"], videoVariantUsable)
    ?? defaultVideoVariantForFamily(families[0]);
}

export function findVideoVariantById(families: VideoModelFamily[], variantId: string): VideoModelVariant | null {
  for (const family of families) {
    const match = family.variants.find((variant) => variant.id === variantId);
    if (match) return match;
  }
  return null;
}

/** The steps that run: a model whose engine sets the count itself (`fixedSteps`) keeps its own. */
export function videoRunSteps(variant: VideoModelVariant | null | undefined, steps: number): number {
  return variant?.fixedSteps ? variant.defaultSteps ?? steps : steps;
}

export function findVideoVariantByRepo(
  families: VideoModelFamily[],
  repo: string | null | undefined,
): VideoModelVariant | null {
  if (!repo) return null;
  for (const family of families) {
    const match = family.variants.find((variant) => variant.repo === repo);
    if (match) return match;
  }
  return null;
}

export function videoDownloadRepos(variant: VideoModelVariant): string[] {
  const repos = [variant.repo];
  if (variant.ggufRepo && variant.ggufFile) repos.push(variant.ggufRepo);
  if (variant.hasLocalData && variant.textEncoderRepo) repos.push(variant.textEncoderRepo);
  return repos;
}

export function videoDownloadStatusForVariant<T extends { state: string }>(
  downloads: Record<string, T>,
  variant: VideoModelVariant,
): T | undefined {
  const exactVariantStatus = downloads[variant.id];
  if (exactVariantStatus) return exactVariantStatus;
  return undefined;
}

export function videoDeleteRepoForVariant<T extends { repo?: string | null }>(
  variant: VideoModelVariant,
  downloadState?: T,
): string {
  const activeRepo = String(downloadState?.repo ?? "").trim();
  if (activeRepo) return activeRepo;
  const primaryLocalRepo = String(variant.primaryLocalRepo ?? "").trim();
  if (primaryLocalRepo) return primaryLocalRepo;
  const [firstLocalRepo] = variant.localDataRepos ?? [];
  if (firstLocalRepo) return firstLocalRepo;
  return variant.repo;
}

/** What a delete of ``repo`` removes for ``variant``: its own repo, or a
 * download it shares with other rows (pinned GGUF, text encoder, another
 * component). */
export type VideoDeleteRepoKind = "primary" | "gguf" | "textEncoder" | "component";

export function videoDeleteRepoKind(variant: VideoModelVariant, repo: string): VideoDeleteRepoKind {
  if (repo === variant.ggufRepo) return "gguf";
  if (repo === variant.textEncoderRepo) return "textEncoder";
  if (repo !== variant.repo) return "component";
  return "primary";
}

export function videoDeleteLabelForRepo(variant: VideoModelVariant, repo: string, fallback = "Delete model"): string {
  switch (videoDeleteRepoKind(variant, repo)) {
    case "gguf":
      return "Delete shared GGUF download";
    case "textEncoder":
      return "Delete shared text encoder download";
    case "component":
      return "Delete shared component download";
    default:
      return fallback;
  }
}

export function videoVariantMatchesDiscoverFilters(
  variant: VideoModelVariant,
  taskFilter: VideoDiscoverTaskFilter,
): boolean {
  if (taskFilter !== "all" && !variant.taskSupport.includes(taskFilter)) {
    return false;
  }
  return true;
}

export function videoDiscoverVariantHaystack(variant: VideoModelVariant): string {
  return [
    variant.name,
    variant.familyName ?? "",
    variant.provider,
    variant.repo,
    variant.runtime,
    variant.recommendedResolution,
    variant.note,
    String(variant.sizeGb),
    String(variant.defaultDurationSeconds),
    variant.taskSupport.join(" "),
    variant.styleTags.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function videoDiscoverFamilyHaystack(family: VideoModelFamily): string {
  return [
    family.name,
    family.provider,
    family.headline,
    family.summary,
    family.updatedLabel,
    family.badges.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function videoDiscoverVariantMatchesQuery(variant: VideoModelVariant, query: string): boolean {
  if (!query) return true;
  return videoDiscoverVariantHaystack(variant).includes(query);
}

export function videoDiscoverFamilyMatchesQuery(family: VideoModelFamily, query: string): boolean {
  if (!query) return true;
  return videoDiscoverFamilyHaystack(family).includes(query);
}

export interface VideoDiscoverMemoryEstimate {
  estimatedPeakGb: number;
  modelFootprintGb: number;
  resolutionLabel: string;
  frameCount: number;
  label: string;
  title: string;
}

function formatVideoDiscoverGb(gb: number): string {
  if (!Number.isFinite(gb) || gb <= 0) return "Unknown";
  return gb >= 10 ? `${gb.toFixed(0)} GB` : `${gb.toFixed(1)} GB`;
}

function parseRecommendedVideoResolution(value: string | null | undefined): { width: number; height: number } {
  const match = /(\d{3,5})\s*[x×]\s*(\d{3,5})/i.exec(value ?? "");
  if (!match) return { width: 832, height: 480 };
  const width = Number.parseInt(match[1], 10);
  const height = Number.parseInt(match[2], 10);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return { width: 832, height: 480 };
  }
  return { width, height };
}

function videoVariantSizeForMemoryEstimate(variant: VideoModelVariant): number {
  // Runtime memory should follow the curated runtime/catalog footprint, not
  // local storage size. Some video repos (notably LTX-2.3 MLX) keep shared
  // components or duplicate sharded weights on disk, so ``onDiskGb`` /
  // live ``coreWeightsGb`` can be much larger than the resident model the
  // Studio actually loads. Keep those fields as storage/download fallbacks
  // only for uncurated rows with no catalog size.
  const candidates = [
    variant.sizeGb,
    variant.coreWeightsGb,
    variant.onDiskGb,
    variant.repoSizeGb,
  ];
  for (const candidate of candidates) {
    if (typeof candidate === "number" && Number.isFinite(candidate) && candidate > 0) {
      return candidate;
    }
  }
  return 0;
}

function defaultFrameCountForVideoVariant(variant: VideoModelVariant): number {
  const seconds = Number.isFinite(variant.defaultDurationSeconds)
    ? variant.defaultDurationSeconds
    : 4;
  const estimated = Math.round(seconds * 8);
  const clamped = Math.max(1, Math.min(257, estimated));
  const remainder = (clamped - 1) % 4;
  if (remainder === 0) return clamped;
  const down = clamped - remainder;
  const up = down + 4;
  return up - clamped < clamped - down ? up : down;
}

export function videoDiscoverMemoryEstimate(variant: VideoModelVariant): VideoDiscoverMemoryEstimate | null {
  const baseModelFootprintGb = videoVariantSizeForMemoryEstimate(variant);
  const hasRuntimeFootprint =
    typeof variant.runtimeFootprintGb === "number"
    && Number.isFinite(variant.runtimeFootprintGb)
    && variant.runtimeFootprintGb > 0;
  if (!(baseModelFootprintGb > 0) && !hasRuntimeFootprint) return null;

  const { width, height } = parseRecommendedVideoResolution(variant.recommendedResolution);
  const frameCount = defaultFrameCountForVideoVariant(variant);
  const safety = assessVideoGenerationSafety({
    width,
    height,
    numFrames: frameCount,
    device: null,
    // Discover is a requirement estimate, not a live compatibility check.
    deviceMemoryGb: 512,
    baseModelFootprintGb,
    runtimeFootprintGb: variant.runtimeFootprintGb,
    runtimeFootprintMpsGb: variant.runtimeFootprintMpsGb,
    runtimeFootprintCudaGb: variant.runtimeFootprintCudaGb,
    runtimeFootprintCpuGb: variant.runtimeFootprintCpuGb,
  });
  const resolutionLabel = `${width}×${height}`;
  const estimatedPeakGb = Math.max(safety.estimatedPeakGb, safety.modelFootprintGb);
  const storageNote = (
    typeof variant.onDiskGb === "number"
    && Number.isFinite(variant.onDiskGb)
    && variant.onDiskGb > 0
    && baseModelFootprintGb > 0
    && variant.onDiskGb > baseModelFootprintGb * 1.25
  )
    ? ` Local storage is ${formatVideoDiscoverGb(variant.onDiskGb)} because the snapshot can include shared or duplicate components; runtime RAM uses the catalog footprint.`
    : "";
  return {
    estimatedPeakGb,
    modelFootprintGb: safety.modelFootprintGb,
    resolutionLabel,
    frameCount,
    label: `~${formatVideoDiscoverGb(estimatedPeakGb)} @ ${resolutionLabel}`,
    title: (
      `Estimated peak RAM/VRAM at ${resolutionLabel} with ${frameCount} frames. Includes resident model memory`
      + (safety.modelFootprintGb > 0 ? ` (~${formatVideoDiscoverGb(safety.modelFootprintGb)})` : "")
      + " plus a temporal attention estimate. Actual usage varies by runtime, frame count, and device."
      + storageNote
    ),
  };
}

/** WebKit's ``fetch()`` (Safari + macOS Tauri's WKWebView) produces the
 * literal string ``"Load failed"`` when it can't reach the server — for
 * example after the Python sidecar dies from an MPS OOM. Chromium produces
 * ``"Failed to fetch"``. Both bubble up unchanged through ``fetchJson`` and
 * land in the runtime status message verbatim, where they read to the user
 * as a Diffusers / video runtime problem rather than a backend transport
 * problem. We translate them here so the Studio shows actionable copy
 * (mentioning Restart Backend) instead of two cryptic words. */
function isFetchTransportError(message: string): boolean {
  const trimmed = message.trim().toLowerCase();
  return (
    trimmed === "load failed"
    || trimmed === "failed to fetch"
    || trimmed === "networkerror when attempting to fetch resource."
    || trimmed.startsWith("networkerror")
  );
}

/** Timeout strings from ``fetchJson`` — the video runtime probe has a 30s
 * cap and will re-throw as ``"Request to /api/video/runtime timed out
 * after 30s"`` when the backend is too slow to answer (e.g. first-boot
 * torch import on Windows with a cold disk). */
function isFetchTimeoutError(message: string): boolean {
  return /\btimed out after\b/i.test(message);
}

export function videoRuntimeErrorStatus(error: unknown): VideoRuntimeStatus {
  const rawMessage = error instanceof Error ? error.message : "";
  let message: string;
  if (isFetchTransportError(rawMessage)) {
    // Don't say "Backend is not responding" — the global BACKEND ONLINE
    // pill is driven from the ``/api/health`` probe and may well still be
    // green while the video runtime probe fails (common during a backend
    // restart, or the first probe of a sidecar's life when torch is
    // importing). Name the specific subsystem so the UI isn't internally
    // contradictory.
    message = "Video runtime did not respond — the backend is likely still loading PyTorch. "
      + "First boot can take 30–60 seconds on Windows or Linux. This page will retry automatically; "
      + "use Restart backend if it persists for more than a minute.";
  } else if (isFetchTimeoutError(rawMessage)) {
    message = "Video runtime probe timed out after 30 seconds — PyTorch is still importing in the backend. "
      + "On Windows/Linux with a cold disk this can take up to ~60 seconds on first boot. "
      + "This page will retry automatically; use Restart backend if it persists for more than a minute.";
  } else {
    message = rawMessage || "Video runtime unavailable.";
  }
  return {
    activeEngine: "unavailable",
    realGenerationAvailable: false,
    message,
    missingDependencies: [],
  };
}

export type VideoGenerationRiskLevel = "safe" | "caution" | "danger";

/** ``vulkan`` as in ``ImageEffectiveDevice``. */
export type VideoEffectiveDevice = "mps" | "cuda" | "vulkan" | "cpu";

export interface VideoGenerationSafety {
  riskLevel: VideoGenerationRiskLevel;
  /** Estimated latent token count (rough — used in the message and for the threshold). */
  latentTokens: number;
  /** Rough upper-bound estimate of peak memory for this request, in GB. The
   * sum of the resident model footprint (weights + text encoder + VAE) and
   * the attention-matrix peak. Consumer-facing. */
  estimatedPeakGb: number;
  /** Resident memory estimate for the model itself (weights + text encoder +
   * VAE, adjusted for device-specific allocator overhead). Zero when the
   * caller didn't pass ``baseModelFootprintGb`` — used to show a breakdown
   * in the Studio capacity line. */
  modelFootprintGb: number;
  /** Device memory we compared against when computing the risk level, in GB. */
  deviceMemoryGb: number;
  /** True if the peak estimate exceeds the device's effective budget. */
  exceedsDevice: boolean;
  /** The model takes more than all the memory of this computer, at any size: "Run anyway" is not offered, the backend refuses it too. */
  cannotRun?: boolean;
  /** The device bucket actually used for the calculation. When the caller
   * passes ``"mps"``/``"cuda"``/``"cpu"`` we echo it back; when the caller
   * passes null/empty (backend probe failed, sidecar dead) we infer from
   * the host OS — Windows/Linux fall through to "cuda", everything else
   * to "mps". The Studio reads this so the always-visible capacity line
   * doesn't say "Apple Silicon" on a Windows RTX 4090 just because the
   * backend probe never came back. */
  effectiveDevice: VideoEffectiveDevice;
  /** True when ``effectiveDevice`` was inferred from the host OS rather
   * than supplied by the backend. Lets the Studio mark the device label
   * as a guess (consistent with how it tags the memory fallback). */
  effectiveDeviceWasInferred: boolean;
  /** An AMD or Intel graphics card: no reading of its own memory, and `deviceMemoryGb` is only a stand-in. */
  cardMemoryUnknown: boolean;
  /** Plain-English reason — null only when riskLevel is "safe". */
  reason: string | null;
  /** Concrete fallback to drop the user back into the safe envelope. Null
   * when the model's resident footprint alone exceeds the safe envelope —
   * in that case, no per-request tweak can recover and the user needs a
   * smaller model or a bigger machine. */
  suggestion: {
    width: number;
    height: number;
    numFrames: number;
    label: string;
  } | null;
}

/** Best-effort host-platform detection for the case where the backend probe
 * never came back (sidecar crashed, "Failed to fetch", first-launch race).
 * We use ``navigator.userAgentData.platform`` when available (modern
 * Chromium) and fall back to ``navigator.platform`` / ``navigator.userAgent``
 * — the WKWebView shipped inside macOS Tauri only exposes the legacy
 * fields, but they're reliable for the macOS-vs-not split.
 *
 * The bucket is intentionally coarse: we only need to decide "should the
 * memory warning say Apple Silicon or this GPU?" so anything that isn't
 * obviously macOS is treated as a CUDA host. Linux without an NVIDIA card
 * still ends up in the CUDA bucket — over-stating the headroom there is
 * less harmful than the inverse (telling a Windows RTX 4090 user that
 * their 24 GB card is "close to the safe limit on Apple Silicon"). */
export function inferDeviceFromHostPlatform(): "mps" | "cuda" {
  if (typeof navigator === "undefined") return "mps";
  // ``userAgentData`` is the modern UA-CH API; it's narrower and more
  // reliable than the deprecated ``platform`` string but isn't supported
  // by Safari / WKWebView yet — hence the layered fallback below.
  const uaData = (navigator as unknown as { userAgentData?: { platform?: string } }).userAgentData;
  const uaDataPlatform = (uaData?.platform ?? "").toLowerCase();
  if (uaDataPlatform) {
    if (uaDataPlatform.includes("mac")) return "mps";
    return "cuda";
  }
  const legacyPlatform = (navigator.platform ?? "").toLowerCase();
  const ua = (navigator.userAgent ?? "").toLowerCase();
  if (legacyPlatform.includes("mac") || ua.includes("mac os")) return "mps";
  return "cuda";
}

/** Default memory baselines when the backend can't tell us. We assume 16 GB
 * on MPS because that's the base-model M1/M2/M3/M4 and it's the most
 * failure-prone config in the wild. On CUDA we assume 12 GB because mid-
 * range consumer cards cluster there (3060, 4070, etc.). CPU gets a small
 * number so we don't accidentally green-light a crash. */
const DEFAULT_MPS_MEMORY_GB = 16;
const DEFAULT_CUDA_MEMORY_GB = 12;
const DEFAULT_CPU_MEMORY_GB = 8;

/** Effective concurrent-head × slab multiplier for the attention peak.
 *
 * Diffusers video pipelines cluster around 12–32 attention heads per block,
 * but only a handful are live concurrently under MPS / flash-attn tiling,
 * and ``softmax(QK^T)·V`` adds one more slab of similar shape. This single
 * constant bakes both factors into one ballpark — the attention term in
 * the overall peak estimate.
 *
 * In practice the Wan-family OOMs on MPS are dominated by the resident
 * model footprint (transformer + UMT5-XXL text encoder + VAE) rather than
 * this attention slab, so the crash-case calibration lives in
 * ``estimateResidentModelGb``. This constant is left modest so the
 * attention-only path (when no model footprint is known) is still
 * reasonable for the Studio defaults on 16 GB base Macs. */
const EFFECTIVE_HEAD_SLAB_MULTIPLIER = 8;

/** Bytes per element for the attention compute path. MPS/CUDA run fp16/bf16,
 * CPU stays in fp32. Matters because the peak-memory estimate we show the
 * user should track what actually gets allocated. */
function bytesPerElementForDevice(device: VideoEffectiveDevice): number {
  if (device === "cpu") return 4;
  return 2;
}

/** Effective share of total device memory available to attention. The OS,
 * model weights, VAE, text encoder, and diffusers overhead all compete — in
 * practice only ~50% of unified memory on MPS is realistically free for the
 * attention peak. CUDA has a dedicated pool, so we reserve only a small
 * driver/runtime carveout rather than treating 30% of VRAM as unavailable. */
function effectiveMemoryBudgetGb(totalGb: number, device: VideoEffectiveDevice): number {
  if (device === "cuda") return totalGb * 0.95;
  // Apple Silicon's Metal ``recommendedMaxWorkingSetSize`` is ~75% of
  // unified memory by default — that's the actual ceiling. Earlier
  // values (0.5, then 0.65) were leaving real headroom unused; Wan 2.2
  // 5B at 22 GB resident on a 64 GB M4 Max kept tripping caution
  // (22/41.6 = 53%) even though it fits in ~33% of total memory.
  // 0.75 matches the real device limit and lets the comparable models
  // clear the caution band.
  if (device === "mps") return totalGb * 0.75;
  return totalGb * 0.5;
}

/** Estimate peak attention-matrix memory in bytes from latent token count.
 *
 * The Q·K^T matrix is ``tokens × tokens × heads × bytes``; in practice only
 * a small subset of heads is live concurrently and fused kernels compute in
 * tiles. Rather than try to model every pipeline's exact head count and
 * kernel, we use a single empirically-calibrated multiplier — see
 * ``EFFECTIVE_HEAD_SLAB_MULTIPLIER``. Over-estimating within reason is the
 * right trade-off: we'd rather the user dial down than silently crash. */
function estimatePeakAttentionBytes(
  latentTokens: number,
  device: VideoEffectiveDevice,
): number {
  const bytesPerElement = bytesPerElementForDevice(device);
  return latentTokens * latentTokens * bytesPerElement * EFFECTIVE_HEAD_SLAB_MULTIPLIER;
}

/** Translate a model's on-disk size into an approximate resident-memory
 * estimate during generation.
 *
 * The on-disk size (from the catalog ``sizeGb``) packs the transformer
 * weights, text encoder (often the dominant term — UMT5-XXL is ~11 GB for
 * Wan 2.1), VAE, and CLIP in fp16. Once the pipeline is live, PyTorch's
 * allocator holds slightly more than that because of intermediate buffers
 * it doesn't aggressively free between denoising steps. On MPS the factor
 * runs ~1.4× in practice (calibrated against the Wan 2.1 1.3B crash on a
 * 64 GB M4 Max: disk = 16.4 GB → resident ≈ 23 GB → peak with attention ≈
 * 27 GB → observed 88 GB under PyTorch's 1.4× watermark). CUDA is tighter
 * because dedicated VRAM + better allocator reuse; CPU sits in between. */
function estimateResidentModelGb(
  baseFootprintGb: number,
  device: VideoEffectiveDevice,
): number {
  if (!(baseFootprintGb > 0) || !Number.isFinite(baseFootprintGb)) return 0;
  const factor = device === "mps" ? 1.4 : device === "cpu" ? 1.3 : 1.05;
  return baseFootprintGb * factor;
}

function positiveRuntimeFootprint(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function runtimeFootprintForDevice(opts: {
  device: VideoEffectiveDevice;
  runtimeFootprintGb?: number | null;
  runtimeFootprintMpsGb?: number | null;
  runtimeFootprintCudaGb?: number | null;
  runtimeFootprintCpuGb?: number | null;
}): number | null {
  if (opts.device === "mps") {
    return positiveRuntimeFootprint(opts.runtimeFootprintMpsGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
  }
  if (opts.device === "cuda") {
    return positiveRuntimeFootprint(opts.runtimeFootprintCudaGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
  }
  return positiveRuntimeFootprint(opts.runtimeFootprintCpuGb) ?? positiveRuntimeFootprint(opts.runtimeFootprintGb);
}

function nf4RuntimeFootprintForRepo(repo: string | null | undefined, runtimeFootprintGb: number): number | null {
  const normalizedRepo = (repo ?? "").toLowerCase();
  if (normalizedRepo.includes("hunyuanvideo")) return 22.0;
  if (normalizedRepo.includes("lightricks/ltx-video")) return 8.0;
  if (!normalizedRepo.includes("wan-ai/wan")) return null;
  if (normalizedRepo.includes("wan2.1-t2v-14b")) return 18.0;
  if (normalizedRepo.includes("wan2.2-t2v-a14b")) return 18.0;
  if (normalizedRepo.includes("wan2.2-ti2v-5b")) return 14.5;
  if (normalizedRepo.includes("wan2.1-t2v-1.3b")) return Math.min(runtimeFootprintGb, 12.5);
  return null;
}

/** When the catalog supplies a CUDA runtime override and we layer the
 * resolution-driven attention term on top, we use 60% of the raw
 * ``attentionPeakGb`` instead of 100%. The raw figure assumes a dense
 * fp16 8-head slab (see ``EFFECTIVE_HEAD_SLAB_MULTIPLIER``); CUDA
 * pipelines with override metadata in practice run with attention
 * slicing / fp8 KV / sequence-parallel kernels that cut the resident
 * peak by roughly that factor. Without the discount the HunyuanVideo
 * 1280×720 × 33 frames NF4 case crosses the danger ratio even though
 * the real run fits inside 24 GB on a 4090. */
const CUDA_OVERRIDE_ATTENTION_DISCOUNT = 0.6;

/** Video working memory per 1,000 latent tokens (``W/16 x H/16 x F/4``) with PyTorch's attention on CUDA, which
 * never holds the full score matrix, so memory grows with the token count rather than its square. Fitted on an
 * RTX 4090 with Wan 2.2 TI2V 5B (model offload): 11.0 / 12.9 / 12.7 / 17.3 GB at 832x480x49, 832x480x121,
 * 1280x704x49 and 1280x704x121, where the quadratic term said 22 / 33 / 31 / 119 GB. */
const CUDA_VIDEO_GB_PER_1K_TOKENS = 0.071;
/** The video runtime's model-offload rule (``video_runtime/defaults.py``): a pipeline taking more than this share
 * of the card is offloaded by component, unless this much would still be free beside it. */
const CUDA_MODEL_OFFLOAD_SHARE = 0.6;
const CUDA_ACTIVATION_HEADROOM_GB = 16;

function cudaVideoActivationGb(latentTokens: number): number {
  return (latentTokens / 1000) * CUDA_VIDEO_GB_PER_1K_TOKENS;
}

/** The share of a pipeline's figure still on the card while it denoises, when the runtime offloads by model. */
const CUDA_OFFLOADED_SHARE = 0.55;

/** True when the runtime would place this pipeline with model CPU offload on a card of ``budgetGb``. */
function cudaOffloadsByModel(modelFootprintGb: number, budgetGb: number): boolean {
  return (
    modelFootprintGb > CUDA_MODEL_OFFLOAD_SHARE * budgetGb
    && budgetGb - modelFootprintGb < CUDA_ACTIVATION_HEADROOM_GB
  );
}

function estimateVideoRequestPeakGb(opts: {
  modelFootprintGb: number;
  attentionPeakGb: number;
  device: VideoEffectiveDevice;
  hasRuntimeFootprintOverride: boolean;
  /** CUDA only: the card's budget, so the estimate follows the runtime's offload placement. */
  cudaBudgetGb?: number;
}): number {
  const { modelFootprintGb, attentionPeakGb, device, hasRuntimeFootprintOverride, cudaBudgetGb } = opts;
  if (device === "cuda" && cudaBudgetGb != null && modelFootprintGb > 0) {
    // Linear activation term (``cudaVideoActivationGb``): whole pipeline plus activations when it stays on the
    // card, one component at a time (0.55 of it) plus activations when the runtime offloads by model.
    return cudaOffloadsByModel(modelFootprintGb, cudaBudgetGb)
      ? modelFootprintGb * CUDA_OFFLOADED_SHARE + attentionPeakGb
      : modelFootprintGb + attentionPeakGb;
  }
  if (device === "cuda" && hasRuntimeFootprintOverride && modelFootprintGb > 0) {
    // Catalog CUDA runtime footprints are phase peaks for pipelines with
    // offload / sequential text-encoder handling. Adding the full attention
    // estimate on top double-counts separate phases: Wan 2.2 5B peaks near
    // 22 GB while text encoding, then drops before denoising. The 0.55×
    // resident factor models the offloaded weights at denoise time;
    // ``CUDA_OVERRIDE_ATTENTION_DISCOUNT`` accounts for attention slicing.
    const slicedAttention = attentionPeakGb * CUDA_OVERRIDE_ATTENTION_DISCOUNT;
    return Math.max(modelFootprintGb, modelFootprintGb * 0.55 + slicedAttention);
  }
  return modelFootprintGb + attentionPeakGb;
}

/**
 * Estimate whether a video generation request is in danger of detonating
 * the inference device. The estimate combines two memory terms:
 *
 *   1. **Resident model footprint** — weights + text encoder + VAE sitting
 *      in memory the whole time. For Wan 2.1 / HunyuanVideo this is the
 *      dominant cost on MPS, where the UMT5-XXL text encoder alone is ~11
 *      GB. Opt-in via ``baseModelFootprintGb``; the Studio passes
 *      ``selectedVariant.sizeGb`` so the warning actually reflects the
 *      real memory pressure the user is about to create.
 *
 *   2. **Attention peak** — scales with ``tokens² × heads × dtype`` where
 *      ``tokens = (W/16) × (H/16) × (F/4)`` for the typical 16× spatial /
 *      4× temporal downsample. Purely request-driven.
 *
 * Thresholds are computed from ``estimatedPeakGb / budgetGb`` so one
 * formula scales cleanly from an 8 GB base M1 to a 128 GB M3 Ultra to a 24
 * GB RTX 4090 — no per-platform tables. When ``deviceMemoryGb`` is null
 * (detection failed), we fall back to conservative defaults; over-warning
 * a beefy machine is strictly better than silently crashing a small one.
 *
 * The returned shape carries the risk level plus the raw numbers so the
 * Studio UI can show "model ≈ 23 GB, this run peak ≈ 27 GB on 32 GB
 * available" even when risk is "safe" — users asked for that framing
 * ("37k latent tokens" is not a number anyone thinks in).
 *
 * Calibration points:
 * - Studio defaults 832×480 × 33 frames (no baseFootprint): stays "safe"
 *   on 16 GB+ — preserves the attention-only heuristic when the caller
 *   doesn't know which model is loaded.
 * - Wan 2.1 T2V 1.3B (baseFootprint 16.4 GB) at 832×480 × 40 frames on a
 *   64 GB M4 Max: lands on "caution" — large but within the bumped MPS
 *   working-set budget after the catalog started carrying resident peaks.
 * - Same Wan config on 128 GB M3 Ultra: stays "safe" — the machine has
 *   real headroom for the 23 GB resident footprint + attention peak.
 * - LTX-Video (baseFootprint 2 GB) at 768×512 × 41 frames on 32 GB:
 *   stays "safe" — small model, proven to run on consumer Macs.
 */
/** Note appended to a warning when a loaded chat model is part of the pressure. */
export function residentModelNote(otherResidentGb: number | null | undefined, count?: number | null): string | null {
  if (!otherResidentGb || otherResidentGb < 0.5) return null;
  const gb = otherResidentGb >= 10 ? otherResidentGb.toFixed(0) : otherResidentGb.toFixed(1);
  // B0229: the figure is every loaded chat model, the active one and those kept warm; say so when there are several.
  if (count && count > 1) {
    return i18next.t("studio:residentChatModelsNote", {
      defaultValue: "{count} loaded chat models hold about {gb} GB of this memory; unloading them frees that.",
      count,
      gb,
    });
  }
  return i18next.t("studio:residentChatModelNote", {
    defaultValue: "A loaded chat model holds about {gb} GB of this memory; unloading it frees that.",
    gb,
  });
}

/** Device budget left for this run once other loaded models are counted. */
export function budgetAfterResidentModels(budgetGb: number, otherResidentGb: number | null | undefined): number {
  const other = otherResidentGb && otherResidentGb > 0 ? otherResidentGb : 0;
  return Math.max(budgetGb * 0.1, budgetGb - other);
}

/** ltx-2-mlx peak growth above its reference clip: 15 GB at 768x512 x 97 frames (38,400
 * latent tokens) and 18 GB at 1280x704 x 121 (109,120) on an M4 Max, so about 3 GB per
 * 70,000 tokens. Two points only; it keeps a 4K, 480-frame request from reading "safe". */
const LTX_REFERENCE_TOKENS = 38_400;
const LTX_GB_PER_TOKEN = 3 / 70_720;

function ltxGrowthGb(latentTokens: number): number {
  return Math.max(0, latentTokens - LTX_REFERENCE_TOKENS) * LTX_GB_PER_TOKEN;
}

interface VideoClipSize {
  width: number;
  height: number;
  numFrames: number;
}

function latentTokensOf(clip: VideoClipSize): number {
  return Math.ceil(clip.width / 16) * Math.ceil(clip.height / 16) * Math.ceil(clip.numFrames / 4);
}

/** The clip made smaller until ``enough`` says stop (or nothing is left to take off). Fewer frames first (the
 * biggest single lever), then the resolution in 64-px steps. Frames stay at ``(n - 1) % 4 == 0`` (Wan / LTX), so the
 * suggestion can be applied as it is; duplicated from useVideoState's ``clampNumFrames`` so this has no hook import. */
function smallerClip(clip: VideoClipSize, enough: (clip: VideoClipSize) => boolean): VideoClipSize {
  let { width, height, numFrames } = clip;
  for (let attempt = 0; attempt < 8; attempt += 1) {
    if (enough({ width, height, numFrames })) break;
    if (numFrames > 17) {
      numFrames = Math.max(17, Math.floor(numFrames * 0.6));
      numFrames -= (numFrames - 1) % 4;
    } else if (width > 480 || height > 320) {
      width = Math.max(480, Math.floor((width * 0.75) / 64) * 64);
      height = Math.max(320, Math.floor((height * 0.75) / 64) * 64);
    } else {
      break;
    }
  }
  return { width, height, numFrames };
}

export function assessVideoGenerationSafety(opts: Parameters<typeof assessVideoGenerationSafetyForBudget>[0]): VideoGenerationSafety {
  const result = assessVideoGenerationSafetyForBudget(opts);
  const note = result.reason ? residentModelNote(opts.otherResidentGb, opts.otherResidentCount) : null;
  return note ? { ...result, reason: `${result.reason} ${note}` } : result;
}

function assessVideoGenerationSafetyForBudget(opts: {
  width: number;
  height: number;
  numFrames: number;
  device: string | null | undefined;
  deviceMemoryGb?: number | null;
  /** On-disk / fp16 size of the selected model (catalog ``sizeGb``). When
   * provided, the estimate includes the resident model footprint — crucial
   * on MPS where the text encoder + weights are the dominant cost. Leave
   * unset for the narrow "attention-only" question. */
  baseModelFootprintGb?: number | null;
  /** Resident peak (catalog ``runtimeFootprintGb``). When provided, used
   * directly — bypasses the ``sizeGb × 1.4`` heuristic. Disk size
   * overstates resident because of duplicate sharded safetensors. */
  runtimeFootprintGb?: number | null;
  runtimeFootprintMpsGb?: number | null;
  runtimeFootprintCudaGb?: number | null;
  runtimeFootprintCpuGb?: number | null;
  /** Diffusers-mirror repo id for the selected model. Drives the NF4
   * footprint lookup when ``useNf4`` is true. Optional — when omitted the
   * heuristic falls back to the bf16 / fp16 path even with the toggle on. */
  repo?: string | null;
  /** When true and the host is CUDA, swap the bf16 resident footprint for
   * the model's NF4 entry. Mirrors the backend's ``useNf4`` field on
   * ``VideoGenerationConfig``. Ignored on MPS (Apple Silicon —
   * bitsandbytes has no Metal kernels) and CPU. */
  useNf4?: boolean | null;
  /** GB already held by loaded chat models (runtime status
   * ``residentModelGb``); the video run cannot use that memory. */
  otherResidentGb?: number | null;
  /** How many chat models hold it (``residentModelCount``), for the note's wording. */
  otherResidentCount?: number | null;
  /** The backend's verdict on this model here, and the clip it is for: when it has a figure, that figure is used. */
  fit?: MemoryFit | null;
  recommendedResolution?: string | null;
  recommendedFrames?: number | null;
  /** True for engines that do not run a full-size attention pass (ltx-2-mlx
   * denoises at half size, then tiles): the peak is the resident footprint, and
   * the diffusers attention heuristic would warn about 42 GB where 18 GB was
   * measured at 1280x704 x 121 frames and 15 GB at 768x512 x 97. */
  skipAttentionEstimate?: boolean;
}): VideoGenerationSafety {
  const {
    width,
    height,
    numFrames,
    device,
    deviceMemoryGb,
    baseModelFootprintGb,
    runtimeFootprintGb,
    runtimeFootprintMpsGb,
    runtimeFootprintCudaGb,
    runtimeFootprintCpuGb,
    repo,
    useNf4,
  } = opts;

  const normalisedDevice = (device ?? "").toLowerCase();
  const isCuda = normalisedDevice.startsWith("cuda");
  const isCpu = normalisedDevice === "cpu";
  const isMps = normalisedDevice === "mps";
  const isVulkan = normalisedDevice === "vulkan";
  // When the backend hasn't told us (probe failed, sidecar dead, "Failed to
  // fetch"), we used to default to "mps" unconditionally. That was wrong on
  // Windows / Linux — a user on an RTX 4090 saw their 24 GB card warned
  // about as if it were "Apple Silicon (MPS) (~8 GB safe)". Now we infer
  // from the host OS so the fallback bucket matches the machine the user is
  // actually on. The macOS branch keeps its old behaviour (MPS-strict).
  const effectiveDevice: VideoEffectiveDevice = isCuda
    ? "cuda"
    : isCpu
      ? "cpu"
      : isMps
        ? "mps"
        : isVulkan
          ? "vulkan"
          : inferDeviceFromHostPlatform();
  const effectiveDeviceWasInferred = !isCuda && !isCpu && !isMps && !isVulkan;
  const cardMemoryUnknown = effectiveDevice === "vulkan" && !(deviceMemoryGb != null && deviceMemoryGb > 0);

  const fallbackMemory =
    effectiveDevice === "cuda"
      ? DEFAULT_CUDA_MEMORY_GB
      : effectiveDevice === "cpu" || effectiveDevice === "vulkan"
        ? DEFAULT_CPU_MEMORY_GB
        : DEFAULT_MPS_MEMORY_GB;
  const totalMemoryGb =
    deviceMemoryGb != null && Number.isFinite(deviceMemoryGb) && deviceMemoryGb > 0
      ? deviceMemoryGb
      : fallbackMemory;
  const budgetGb = budgetAfterResidentModels(
    effectiveMemoryBudgetGb(totalMemoryGb, effectiveDevice), opts.otherResidentGb,
  );

  const baseFootprint =
    baseModelFootprintGb != null
    && Number.isFinite(baseModelFootprintGb)
    && baseModelFootprintGb > 0
      ? baseModelFootprintGb
      : 0;
  // Prefer explicit runtime footprint when the catalog supplies one — it
  // already reflects resident peak. Otherwise estimate from disk size.
  let runtimeOverrideGb = runtimeFootprintForDevice({
    device: effectiveDevice,
    runtimeFootprintGb,
    runtimeFootprintMpsGb,
    runtimeFootprintCudaGb,
    runtimeFootprintCpuGb,
  });
  if (effectiveDevice === "cuda" && useNf4 && runtimeOverrideGb != null) {
    const nf4RuntimeFootprintGb = nf4RuntimeFootprintForRepo(repo, runtimeOverrideGb);
    if (nf4RuntimeFootprintGb != null) {
      runtimeOverrideGb = Math.min(runtimeOverrideGb, nf4RuntimeFootprintGb);
    }
  }
  const hasRuntimeFootprintOverride = runtimeOverrideGb != null;
  const modelFootprintGb =
    runtimeOverrideGb == null
      ? estimateResidentModelGb(baseFootprint, effectiveDevice)
      : runtimeOverrideGb;

  if (
    !Number.isFinite(width)
    || !Number.isFinite(height)
    || !Number.isFinite(numFrames)
    || width <= 0
    || height <= 0
    || numFrames <= 0
  ) {
    return {
      riskLevel: "safe",
      latentTokens: 0,
      estimatedPeakGb: 0,
      modelFootprintGb: 0,
      deviceMemoryGb: totalMemoryGb,
      exceedsDevice: false,
      effectiveDevice,
      effectiveDeviceWasInferred,
      cardMemoryUnknown,
      reason: null,
      suggestion: null,
    };
  }

  const latentTokens = latentTokensOf({ width, height, numFrames });
  const linearCuda = effectiveDevice === "cuda" && !opts.skipAttentionEstimate;
  const activationGb = (tokens: number): number => (
    opts.skipAttentionEstimate
      ? ltxGrowthGb(tokens)
      : linearCuda
        ? cudaVideoActivationGb(tokens)
        : estimatePeakAttentionBytes(tokens, effectiveDevice) / 1024 ** 3
  );
  const judgedFit = usableFit(opts.fit);
  if (judgedFit) {
    const recommended = {
      ...parseRecommendedVideoResolution(opts.recommendedResolution),
      numFrames: opts.recommendedFrames ?? numFrames,
    };
    const nf4Gb = effectiveDevice === "cuda" && useNf4 && !judgedFit.systemMemory ? nf4RuntimeFootprintForRepo(repo, judgedFit.needGb) : null;
    const fit = nf4Gb == null ? judgedFit : { ...judgedFit, needGb: Math.min(judgedFit.needGb, nf4Gb) };
    const freeGb = budgetAfterResidentModels(fit.usableGb, fit.systemMemory ? null : opts.otherResidentGb);
    const judgeClip = (clip: VideoClipSize) => {
      if (fit.systemMemory) return judgeByFit(fit, 0, freeGb);
      const workingGb = activationGb(latentTokensOf(clip));
      let growthGb = workingGb - activationGb(latentTokensOf(recommended));
      // With the model's parts moved on and off the card, the figure is the peak of its largest phase, and a larger
      // clip adds to it only once the denoising itself takes more than that.
      if (linearCuda && fit.inParts && growthGb > 0) {
        growthGb = Math.min(growthGb, Math.max(0, fit.needGb * CUDA_OFFLOADED_SHARE + workingGb - fit.needGb));
      }
      // A smaller clip frees memory on a graphics card (measured there). The memory check before a run on shared
      // memory asks for the model's whole figure at any size, so it is not counted there.
      return judgeByFit(fit, linearCuda ? growthGb : Math.max(0, growthGb), freeGb);
    };
    const clip = { width, height, numFrames };
    const judged = judgeClip(clip);
    let suggested: VideoClipSize | null = null;
    if (judged.riskLevel !== "safe" && !judged.modelTooLarge) {
      suggested = latentTokens > latentTokensOf(recommended) ? recommended : null;
    } else if (judged.riskLevel !== "safe" && linearCuda) {
      const smaller = smallerClip(clip, (next) => judgeClip(next).riskLevel !== "danger");
      suggested = judgeClip(smaller).riskLevel === "danger" ? null : smaller;
    }
    return {
      riskLevel: judged.riskLevel,
      latentTokens,
      estimatedPeakGb: judged.peakGb,
      modelFootprintGb: fit.needGb,
      deviceMemoryGb: totalMemoryGb,
      exceedsDevice: judged.peakGb > freeGb,
      cannotRun: Boolean(fit.overTotal),
      effectiveDevice,
      effectiveDeviceWasInferred,
      cardMemoryUnknown,
      reason: fitReason(fit, judged, freeGb),
      suggestion: suggested && {
        ...suggested,
        label: `${suggested.width}×${suggested.height} · ${suggested.numFrames} frames`,
      },
    };
  }

  const attentionPeakGb = activationGb(latentTokens);
  const estimatedPeakGb = estimateVideoRequestPeakGb({
    modelFootprintGb,
    attentionPeakGb,
    device: effectiveDevice,
    hasRuntimeFootprintOverride,
    cudaBudgetGb: linearCuda ? budgetGb : undefined,
  });

  // Risk thresholds expressed as a fraction of the effective memory
  // budget (the post-OS-and-overhead ceiling, see effectiveMemoryBudgetGb).
  // MPS still gets a slightly earlier warning than CUDA because Metal
  // asserts at the ceiling rather than surfacing a catchable OOM, but
  // 0.5 was far too aggressive — a 27 GB peak on a 64 GB M4 Max
  // (budget 48 GB → 56 % of budget, 42 % of total memory) was lighting
  // up "close to the safe limit". Aligns with the image-side
  // ``riskRatios`` for MPS (caution 0.8, danger 0.95).
  const cautionRatio = effectiveDevice === "cuda" ? 0.85 : 0.8;
  const dangerRatio = effectiveDevice === "cuda" ? 1.0 : 0.95;
  const ratio = estimatedPeakGb / budgetGb;
  const exceedsDevice = estimatedPeakGb > budgetGb;
  const riskLevel: VideoGenerationRiskLevel =
    ratio >= dangerRatio ? "danger" : ratio >= cautionRatio ? "caution" : "safe";

  if (riskLevel === "safe") {
    return {
      riskLevel,
      latentTokens,
      estimatedPeakGb,
      modelFootprintGb,
      deviceMemoryGb: totalMemoryGb,
      exceedsDevice,
      effectiveDevice,
      effectiveDeviceWasInferred,
      cardMemoryUnknown,
      reason: null,
      suggestion: null,
    };
  }

  const fmt = (g: number) => (g >= 10 ? g.toFixed(0) : g.toFixed(1));
  const platform =
    effectiveDevice === "cuda" || effectiveDevice === "vulkan"
      ? "this GPU"
      : effectiveDevice === "cpu"
        ? "CPU generation"
        : "Apple Silicon (MPS)";

  // Short-circuit the suggestion loop when the model's resident footprint
  // alone is too big for this device. No matter how small the request,
  // the weights + text encoder still have to live in memory — the right
  // answer is "pick a smaller model or run on a bigger machine", not
  // "try 480×320 × 17 frames" (which would also crash). We threshold at
  // the caution ratio rather than danger so we don't hand back bogus
  // suggestions in the caution band either.
  //
  // Backend reality: ``video_runtime.py::_ensure_pipeline`` wraps the
  // ``pipeline.to(device)`` call in try/except (RuntimeError, MemoryError)
  // and falls back to ``enable_sequential_cpu_offload()`` when it OOMs --
  // peak memory drops to ~max(largest_module) + activations (~5-7 GB for
  // CogVideoX 2B, ~8-10 GB for Wan 2.2 5B). So "model footprint > device
  // budget" is not actually fatal on diffusers pipelines that expose the
  // offload hook; the user just trades wall-time for memory headroom.
  // Translate the message accordingly instead of telling them to give up.
  const safeRatioTarget = cautionRatio * 0.7; // leave a real margin after apply
  if (modelFootprintGb > cautionRatio * budgetGb) {
    const comfortBudgetGb = cautionRatio * budgetGb;
    const highRiskBudgetGb = dangerRatio * budgetGb;
    const reasonVars = {
      model: fmt(modelFootprintGb),
      peak: fmt(estimatedPeakGb),
      platform,
      total: fmt(totalMemoryGb),
      working: fmt(budgetGb),
      comfort: fmt(comfortBudgetGb),
      highRisk: fmt(highRiskBudgetGb),
      offloadDevice: effectiveDevice === "cuda" ? "GPU" : "device",
    };
    const reason =
      riskLevel === "danger"
        ? modelFootprintGb > budgetGb
          ? i18next.t("videoStudio.safety.reasonDangerOver", {
              ns: "studio",
              ...reasonVars,
              defaultValue: "The model needs ~{model} GB resident at the standard placement, but {platform} with {total} GB total only has ~{working} GB safely available. The runtime will fall back to sequential CPU offload automatically -- generation will succeed but each step will be a few times slower because submodules swap between CPU and {offloadDevice} memory each pass. For full-speed generation, pick a smaller model (LTX-Video is ~2 GB resident) or a machine with more memory.",
            })
          : i18next.t("videoStudio.safety.reasonDangerNear", {
              ns: "studio",
              ...reasonVars,
              defaultValue: "The model needs ~{model} GB resident and this run peaks around ~{peak} GB. On {platform} with {total} GB total, that's above the high-risk threshold (~{highRisk} GB) and close to the estimated working set (~{working} GB). The runtime may engage CPU offload to make it fit -- lower the settings or pick a smaller model if you want full-speed generation.",
            })
        : i18next.t("videoStudio.safety.reasonCaution", {
            ns: "studio",
            ...reasonVars,
            defaultValue: "The model needs ~{model} GB resident. On {platform} with {total} GB total, that's above the conservative comfort target (~{comfort} GB) but below the estimated working set (~{working} GB). Generation should fit; lower the settings if it becomes unstable.",
          });
    return {
      riskLevel,
      latentTokens,
      estimatedPeakGb,
      modelFootprintGb,
      deviceMemoryGb: totalMemoryGb,
      exceedsDevice,
      effectiveDevice,
      effectiveDeviceWasInferred,
      cardMemoryUnknown,
      reason,
      suggestion: null,
    };
  }

  const suggested = smallerClip({ width, height, numFrames }, (clip) => {
    const peakGb = estimateVideoRequestPeakGb({
      modelFootprintGb,
      attentionPeakGb: activationGb(latentTokensOf(clip)),
      device: effectiveDevice,
      hasRuntimeFootprintOverride,
      cudaBudgetGb: linearCuda ? budgetGb : undefined,
    });
    return peakGb / budgetGb < safeRatioTarget;
  });

  const breakdown =
    modelFootprintGb > 0
      ? ` (model ≈ ${fmt(modelFootprintGb)} GB + attention ≈ ${fmt(attentionPeakGb)} GB)`
      : "";
  const reason =
    riskLevel === "danger"
      ? `These settings would need around ${fmt(estimatedPeakGb)} GB of peak memory${breakdown} — above what ${platform} can safely allocate (~${fmt(budgetGb)} GB of ${fmt(totalMemoryGb)} GB total). Generation is likely to crash the backend.`
      : `These settings need around ${fmt(estimatedPeakGb)} GB of peak memory${breakdown} — close to the safe limit on ${platform} (~${fmt(budgetGb)} GB of ${fmt(totalMemoryGb)} GB total). Generation may run slowly or fail.`;

  return {
    riskLevel,
    latentTokens,
    estimatedPeakGb,
    modelFootprintGb,
    deviceMemoryGb: totalMemoryGb,
    exceedsDevice,
    effectiveDevice,
    effectiveDeviceWasInferred,
    cardMemoryUnknown,
    reason,
    suggestion: {
      ...suggested,
      label: `${suggested.width}×${suggested.height} · ${suggested.numFrames} frames`,
    },
  };
}
