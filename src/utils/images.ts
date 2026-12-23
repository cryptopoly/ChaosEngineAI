import i18next from "i18next";
import type { ImageModelFamily, ImageModelVariant, ImageOutputArtifact } from "../types";
import type { ImageDiscoverTaskFilter, ImageDiscoverAccessFilter, ImageGalleryOrientationFilter } from "../types/image";
import { fitReason, judgeByFit, usableFit, type MemoryFit } from "./fitMemory";
import { openingModel } from "./openingModel";
import { budgetAfterResidentModels, inferDeviceFromHostPlatform, residentModelNote } from "./videos";

export function flattenImageVariants(families: ImageModelFamily[]): ImageModelVariant[] {
  return families.flatMap((family) => family.variants);
}

export function defaultImageVariantForFamily(family?: ImageModelFamily | null): ImageModelVariant | null {
  if (!family) return null;
  return family.variants.find((variant) => variant.id === family.defaultVariantId) ?? family.variants[0] ?? null;
}

/** FU-478: true when the row's engine is known to be missing here: the backend's mark (M1), or a Nunchaku row
 * while the Nunchaku package is not installed. ``nunchakuAvailable`` is ``null`` until the backend has said, which
 * counts as not missing. */
export function imageVariantEngineMissing(
  variant: Pick<ImageModelVariant, "nunchakuRepo" | "engineMissing">,
  nunchakuAvailable: boolean | null,
): boolean {
  return Boolean(variant.engineMissing) || (Boolean(variant.nunchakuRepo) && nunchakuAvailable === false);
}

/**
 * The size a run is made at with Preview on, as the backend works it out: 512 px on the long edge, then raised to
 * the model's smallest side (``_apply_draft_resolution`` and ``_apply_min_side`` in app.py).
 */
export function previewSize(width: number, height: number, minSide?: number | null): { width: number; height: number } {
  const scale = 512 / Math.max(width, height);
  const drafted = (side: number) => (scale >= 1 ? side : Math.max(256, Math.floor(Math.round(side * scale) / 8) * 8));
  const size = { width: drafted(width), height: drafted(height) };
  const raise = (minSide ?? 0) / Math.min(size.width, size.height);
  if (raise <= 1) return size;
  const raised = (side: number) => Math.round((side * raise) / 16) * 16;
  return { width: raised(size.width), height: raised(size.height) };
}

/** Whether pictures can be made with this row now: it is installed and what it runs on is here. The one place that says so. */
export function imageVariantUsable(variant: ImageModelVariant | null | undefined, nunchakuAvailable: boolean | null): boolean {
  return variant?.availableLocally === true && !imageVariantEngineMissing(variant, nunchakuAvailable);
}

/** The row Image Studio opens on (see ``openingModel``), else the first family's default. */
export function defaultImageVariantFor(
  families: ImageModelFamily[],
  nunchakuAvailable: boolean | null,
): ImageModelVariant | null {
  return (
    openingModel(
      flattenImageVariants(families),
      ["pictures", "pictures-look"],
      (variant) => imageVariantUsable(variant, nunchakuAvailable),
    ) ?? defaultImageVariantForFamily(families[0])
  );
}

export function findImageVariantById(families: ImageModelFamily[], variantId: string): ImageModelVariant | null {
  for (const family of families) {
    const match = family.variants.find((variant) => variant.id === variantId);
    if (match) return match;
  }
  return null;
}

export function findImageVariantByRepo(families: ImageModelFamily[], repo: string | null | undefined): ImageModelVariant | null {
  if (!repo) return null;
  for (const family of families) {
    const match = family.variants.find((variant) => variant.repo === repo);
    if (match) return match;
  }
  return null;
}

/** The repo a variant's download, pause and delete go to: a Nunchaku row downloads under its pack
 * (the backend brings the base repo's text encoders and VAE with it), every other row under its repo. */
export function imageDownloadRepo(variant: Pick<ImageModelVariant, "repo" | "nunchakuRepo">): string {
  return variant.nunchakuRepo || variant.repo;
}

/** The one file a row runs from in its own GGUF repo, which may hold other rows' files too (FLUX 3 Klein, 8-bit and
 * 4-bit). Null for a row whose download is its whole repo. */
export function imageDownloadFile(variant: Pick<ImageModelVariant, "repo" | "ggufRepo" | "ggufFile">): string | null {
  return variant.ggufRepo === variant.repo ? variant.ggufFile ?? null : null;
}

export function imageRuntimeKind(label?: string | null) {
  const lowered = (label ?? "").toLowerCase();
  if (lowered.includes("placeholder")) return "placeholder";
  if (lowered.includes("diffusers")) return "diffusers";
  return "other";
}

export function imageOrientation(width: number, height: number): Exclude<ImageGalleryOrientationFilter, "all"> {
  if (width === height) return "square";
  return width > height ? "landscape" : "portrait";
}

export function imageArtifactTimestamp(artifact: ImageOutputArtifact) {
  const timestamp = Date.parse(artifact.createdAt);
  return Number.isNaN(timestamp) ? 0 : timestamp;
}

export function imageVariantMatchesDiscoverFilters(
  variant: ImageModelVariant,
  taskFilter: ImageDiscoverTaskFilter,
  accessFilter: ImageDiscoverAccessFilter,
) {
  if (taskFilter !== "all" && !variant.taskSupport.includes(taskFilter)) {
    return false;
  }
  if (accessFilter === "open" && variant.gated === true) {
    return false;
  }
  if (accessFilter === "gated" && variant.gated !== true) {
    return false;
  }
  return true;
}

export function imageDiscoverVariantHaystack(variant: ImageModelVariant) {
  return [
    variant.name,
    variant.familyName ?? "",
    variant.provider,
    variant.repo,
    variant.runtime,
    variant.recommendedResolution,
    variant.note,
    variant.updatedLabel ?? "",
    variant.license ?? "",
    variant.pipelineTag ?? "",
    variant.downloadsLabel ?? "",
    variant.likesLabel ?? "",
    String(variant.sizeGb),
    String(variant.repoSizeGb ?? ""),
    String(variant.coreWeightsGb ?? ""),
    variant.gated ? "gated access" : "open access",
    variant.taskSupport.join(" "),
    variant.styleTags.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function imageDiscoverFamilyHaystack(family: ImageModelFamily) {
  return [
    family.name,
    family.provider,
    family.headline,
    family.summary,
    family.updatedLabel,
    family.badges.join(" "),
    ...family.variants.map((variant) => imageDiscoverVariantHaystack(variant)),
  ]
    .join(" ")
    .toLowerCase();
}

export function imageDiscoverVariantMatchesQuery(variant: ImageModelVariant, query: string) {
  if (!query) return true;
  return imageDiscoverVariantHaystack(variant).includes(query);
}

export function imageDiscoverFamilyMatchesQuery(family: ImageModelFamily, query: string) {
  if (!query) return true;
  return imageDiscoverFamilyHaystack(family).includes(query);
}

export interface ImageDiscoverMemoryEstimate {
  estimatedPeakGb: number;
  modelFootprintGb: number;
  resolutionLabel: string;
  label: string;
  title: string;
}

function formatImageDiscoverGb(gb: number): string {
  if (!Number.isFinite(gb) || gb <= 0) return "Unknown";
  return gb >= 10 ? `${gb.toFixed(0)} GB` : `${gb.toFixed(1)} GB`;
}

function parseRecommendedImageResolution(value: string | null | undefined): { width: number; height: number } {
  const match = /(\d{3,5})\s*[x×]\s*(\d{3,5})/i.exec(value ?? "");
  if (!match) return { width: 1024, height: 1024 };
  const width = Number.parseInt(match[1], 10);
  const height = Number.parseInt(match[2], 10);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return { width: 1024, height: 1024 };
  }
  return { width, height };
}

/** The size to estimate from when the backend sent no fit figure. The catalogue's size comes first (M3): the Hub's
 * ``coreWeightsGb`` adds up every weights file in the repo, which is several copies of the same model for SDXL. */
export function imageVariantSizeForMemoryEstimate(variant: ImageModelVariant): number {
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

export function imageDiscoverMemoryEstimate(variant: ImageModelVariant): ImageDiscoverMemoryEstimate | null {
  const baseModelFootprintGb = imageVariantSizeForMemoryEstimate(variant);
  if (!(baseModelFootprintGb > 0)) return null;

  const { width, height } = parseRecommendedImageResolution(variant.recommendedResolution);
  const safety = assessImageGenerationSafety({
    width,
    height,
    device: null,
    // Discover does not know the exact target device memory yet. Use a large
    // budget so this function is only a requirement estimate; Studio still
    // computes the actual risk against the live backend/device.
    deviceMemoryGb: 512,
    baseModelFootprintGb,
    runtimeFootprintGb: variant.runtimeFootprintGb,
    runtimeFootprintMpsGb: variant.runtimeFootprintMpsGb,
    runtimeFootprintCudaGb: variant.runtimeFootprintCudaGb,
    runtimeFootprintCpuGb: variant.runtimeFootprintCpuGb,
    repo: variant.repo,
    ggufFile: variant.ggufFile,
    engine: variant.engine,
  });
  const resolutionLabel = `${width}×${height}`;
  const estimatedPeakGb = Math.max(safety.estimatedPeakGb, safety.modelFootprintGb);
  return {
    estimatedPeakGb,
    modelFootprintGb: safety.modelFootprintGb,
    resolutionLabel,
    label: `~${formatImageDiscoverGb(estimatedPeakGb)} @ ${resolutionLabel}`,
    title: (
      `Estimated peak RAM/VRAM at ${resolutionLabel}. Includes model/text encoder residency`
      + (safety.modelFootprintGb > 0 ? ` (~${formatImageDiscoverGb(safety.modelFootprintGb)})` : "")
      + " plus a resolution-dependent attention estimate. Actual usage varies by runtime and device."
    ),
  };
}

// ---------------------------------------------------------------------------
// Generation safety heuristic
// ---------------------------------------------------------------------------
// Port of ``assessVideoGenerationSafety`` without the frame-count / temporal
// dimension. Image pipelines share the two-term memory model:
//   - Resident model footprint (weights + text encoder(s) + VAE). Dominates
//     on MPS for FLUX / HiDream / SD3.5 Large where fp16 weights are 23 GB+.
//   - Attention peak ≈ tokens² × heads × dtype where tokens = (W/8) × (H/8)
//     for the 8× spatial downsample most diffusion models use. No temporal
//     term → much smaller than video, but still enough to OOM at 2K+.
//
// Thresholds track the runtime path rather than raw model size. MPS uses
// Apple's ~75% recommended working-set ceiling; CUDA uses dedicated VRAM and
// the runtime's FLUX offload path; CPU uses system RAM with a conservative
// allowance because swapping makes "will it finish?" much less predictable.

export type ImageGenerationRiskLevel = "safe" | "caution" | "danger";
/** ``vulkan`` is a graphics card without CUDA, which only stable-diffusion.cpp runs on (D0297). The app does not know
 * that card's own memory, so its budget is the careful one of the processor. */
export type ImageEffectiveDevice = "mps" | "cuda" | "vulkan" | "cpu";

export interface ImageGenerationSafety {
  riskLevel: ImageGenerationRiskLevel;
  estimatedPeakGb: number;
  modelFootprintGb: number;
  deviceMemoryGb: number;
  exceedsDevice: boolean;
  /** The model takes more than all the memory of this computer, at any size: "Run anyway" is not offered, the backend refuses it too. */
  cannotRun?: boolean;
  effectiveDevice: ImageEffectiveDevice;
  effectiveDeviceWasInferred: boolean;
  /** An AMD or Intel graphics card: no reading of its own memory, and `deviceMemoryGb` is only a stand-in. */
  cardMemoryUnknown: boolean;
  reason: string | null;
  suggestion: { width: number; height: number; label: string } | null;
}

const DEFAULT_MPS_MEMORY_GB = 16;
const DEFAULT_CUDA_MEMORY_GB = 12;
const DEFAULT_CPU_MEMORY_GB = 8;

// Attention slab multiplier — same rationale as video, smaller constant
// because image transformers cluster around 8-16 heads per block rather
// than the 16-32 video models use, and there's no temporal term fighting
// the budget. This keeps 1024px FLUX on a 64 GB MPS machine clear while
// still flagging 2K FLUX where attention starts competing with weights.
const IMAGE_HEAD_SLAB_MULTIPLIER = 4;

function bytesPerElement(device: ImageEffectiveDevice): number {
  return device === "cpu" ? 4 : 2;
}

function effectiveBudgetGb(totalGb: number, device: ImageEffectiveDevice): number {
  if (device === "cuda") return totalGb * 0.9;
  if (device === "mps") return totalGb * 0.75;
  return totalGb * 0.6;
}

function riskRatios(device: ImageEffectiveDevice): { caution: number; danger: number } {
  if (device === "cuda") return { caution: 0.85, danger: 1.0 };
  if (device === "mps") return { caution: 0.8, danger: 0.95 };
  return { caution: 0.75, danger: 0.95 };
}

function estimatePeakAttentionBytes(latentTokens: number, device: ImageEffectiveDevice): number {
  return latentTokens * latentTokens * bytesPerElement(device) * IMAGE_HEAD_SLAB_MULTIPLIER;
}

/** The engine that runs a variant. ``mflux`` (MLX) and ``sdcpp``
 * (stable-diffusion.cpp) are separate processes with their own memory
 * behaviour; anything else is the in-process diffusers pipeline. */
type ImageEngine = "diffusers" | "mflux" | "sdcpp";

function imageEngine(engine?: string | null): ImageEngine {
  return engine === "mflux" || engine === "sdcpp" ? engine : "diffusers";
}

// mflux and sd.cpp use fused attention (MLX SDPA, sd.cpp ``--fa``), which
// never holds the full score matrix. Their working set grows roughly with
// pixel count, so allow 15% of the model per extra megapixel above 1024².
const FUSED_ATTENTION_EXTRA_SHARE_PER_MEGAPIXEL = 0.15;
// Diffusers on CUDA: working memory at 1 megapixel, and per megapixel above it (mostly the VAE decode).
const CUDA_IMAGE_ACTIVATION_BASE_GB = 1.5;
const CUDA_IMAGE_GB_PER_EXTRA_MEGAPIXEL = 2.0;

function estimateActivationGb(
  width: number,
  height: number,
  device: ImageEffectiveDevice,
  engine: ImageEngine,
  modelFootprintGb: number,
): number {
  if (engine !== "diffusers") {
    const extraMegapixels = Math.max(0, (width * height) / (1024 * 1024) - 1);
    return modelFootprintGb * FUSED_ATTENTION_EXTRA_SHARE_PER_MEGAPIXEL * extraMegapixels;
  }
  if (device === "cuda") {
    // PyTorch's attention on CUDA (flash / memory-efficient SDPA) never holds the full score matrix, so memory
    // grows with the pixel count, not its square. Measured on an RTX 4090 (FLUX.2 Klein 4B, model offload):
    // 9.1 / 10.0 / 15.6 GB at 1024 / 1536 / 2048 px, where the quadratic term said 9.2 / 17.3 / 39.2 GB.
    const megapixels = (width * height) / (1024 * 1024);
    return CUDA_IMAGE_ACTIVATION_BASE_GB + CUDA_IMAGE_GB_PER_EXTRA_MEGAPIXEL * Math.max(0, megapixels - 1);
  }
  const latentTokens = Math.ceil(width / 8) * Math.ceil(height / 8);
  return estimatePeakAttentionBytes(latentTokens, device) / 1024 ** 3;
}

function isFluxRepo(repo?: string | null): boolean {
  return (repo ?? "").toLowerCase().includes("flux");
}

function runsOnCpuForMps(repo?: string | null): boolean {
  // image_runtime.py intentionally routes Qwen-Image away from MPS because
  // the naive fp16 MPS path can produce black outputs. Keep the warning and
  // capacity math aligned with the backend's actual execution device.
  return (repo ?? "").toLowerCase().includes("qwen-image");
}

function estimateResidentModelGb(
  baseGb: number,
  device: ImageEffectiveDevice,
  repo?: string | null,
  ggufFile?: string | null,
  engine: ImageEngine = "diffusers",
): number {
  if (!(baseGb > 0) || !Number.isFinite(baseGb)) return 0;
  // MLX maps the weights as they are, with no PyTorch allocator watermark;
  // sd.cpp adds its companion files (text encoder, VAE) and compute buffers,
  // which catalog rows give as a runtime footprint when they are known.
  if (engine === "mflux") return baseGb;
  if (engine === "sdcpp") return baseGb * 1.1;
  const flux = isFluxRepo(repo);
  const hasExplicitQuant = Boolean(ggufFile);
  if (flux && hasExplicitQuant) {
    // GGUF image variants quantize only the FLUX transformer. Diffusers still
    // loads the base repo's text encoders + VAE (9.9 GB), and a picture works
    // in about 4.5 GB; the catalogue's FLUX.1 rows count the same.
    if (device === "cuda") return baseGb + 11.5;
    return device === "mps" ? baseGb + 14.4 : baseGb + 18;
  }
  if (flux && !hasExplicitQuant) {
    // Mirrors image_runtime.py:
    // - MPS quantizes FLUX's transformer to int8wo before pipeline load.
    // - CUDA uses model CPU offload and tries NF4 for the transformer.
    // So the accelerator working set is much smaller than fp16 disk size.
    if (device === "mps") return baseGb * 0.75;
    if (device === "cuda") return Math.min(baseGb * 0.45, 11);
  }
  const factor = device === "mps" ? 1.15 : device === "cpu" ? 1.25 : 1.05;
  return baseGb * factor;
}

function positiveRuntimeFootprint(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function runtimeFootprintForDevice(opts: {
  device: ImageEffectiveDevice;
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

/**
 * Assess whether an image generation request is likely to detonate the
 * inference device. Same shape as ``assessVideoGenerationSafety`` without
 * the frame-count dimension. See that function for the calibration story.
 *
 * Calibration points (all with ``baseModelFootprintGb`` supplied):
 * - SD 1.5 (4 GB) at 1024×1024 on 16 GB MPS: safe.
 * - SDXL (13 GB) at 1024×1024 on 16 GB MPS: danger/tight.
 * - FLUX schnell/dev standard at 1024×1024 on 64 GB MPS: safe; runtime uses int8wo.
 * - FLUX standard at 1024×1024 on 16 GB MPS: danger.
 * - FLUX standard at 2048×2048 on 64 GB MPS: danger from attention peak.
 * - HiDream (47 GB) at 1024×1024 on 64 GB MPS: caution.
 */
export function assessImageGenerationSafety(opts: Parameters<typeof assessImageGenerationSafetyForBudget>[0]): ImageGenerationSafety {
  const result = assessImageGenerationSafetyForBudget(opts);
  const note = result.reason ? residentModelNote(opts.otherResidentGb, opts.otherResidentCount) : null;
  return note ? { ...result, reason: `${result.reason} ${note}` } : result;
}

function assessImageGenerationSafetyForBudget(opts: {
  width: number;
  height: number;
  device: string | null | undefined;
  deviceMemoryGb?: number | null;
  baseModelFootprintGb?: number | null;
  runtimeFootprintGb?: number | null;
  runtimeFootprintMpsGb?: number | null;
  runtimeFootprintCudaGb?: number | null;
  runtimeFootprintCpuGb?: number | null;
  repo?: string | null;
  ggufFile?: string | null;
  /** Variant ``engine`` from the catalog (``mflux`` / ``sdcpp``); absent for diffusers. */
  engine?: string | null;
  /** The backend's verdict on this model here, and the size it is for: when it has a figure, that figure is used. */
  fit?: MemoryFit | null;
  recommendedResolution?: string | null;
  /** GB already held by loaded chat models (runtime status ``residentModelGb``). */
  otherResidentGb?: number | null;
  /** How many chat models hold it (``residentModelCount``), for the note's wording. */
  otherResidentCount?: number | null;
}): ImageGenerationSafety {
  const {
    width,
    height,
    device,
    deviceMemoryGb,
    baseModelFootprintGb,
    runtimeFootprintGb,
    runtimeFootprintMpsGb,
    runtimeFootprintCudaGb,
    runtimeFootprintCpuGb,
    repo,
    ggufFile,
  } = opts;
  const engine = imageEngine(opts.engine);

  const normalised = (device ?? "").toLowerCase();
  const isCuda = normalised.startsWith("cuda");
  const isCpu = normalised === "cpu";
  const isMps = normalised === "mps";
  const isVulkan = normalised === "vulkan";
  let effectiveDevice: ImageEffectiveDevice = isCuda
    ? "cuda"
    : isCpu
      ? "cpu"
      : isMps
        ? "mps"
        : isVulkan
          ? "vulkan"
          : inferDeviceFromHostPlatform();
  if (engine === "mflux") {
    // MLX runs on the Apple GPU whatever the diffusers device probe says.
    effectiveDevice = "mps";
  } else if (engine === "diffusers" && effectiveDevice === "mps" && runsOnCpuForMps(repo)) {
    // Only the diffusers pipeline sends Qwen-Image to the CPU on a Mac.
    effectiveDevice = "cpu";
  }
  const effectiveDeviceWasInferred = !isCuda && !isCpu && !isMps && !isVulkan;
  const cardMemoryUnknown = effectiveDevice === "vulkan" && !(deviceMemoryGb != null && deviceMemoryGb > 0);

  const fallback =
    effectiveDevice === "cuda"
      ? DEFAULT_CUDA_MEMORY_GB
      : effectiveDevice === "cpu" || effectiveDevice === "vulkan"
        ? DEFAULT_CPU_MEMORY_GB
        : DEFAULT_MPS_MEMORY_GB;
  const totalMemoryGb =
    deviceMemoryGb != null && Number.isFinite(deviceMemoryGb) && deviceMemoryGb > 0
      ? deviceMemoryGb
      : fallback;
  const budgetGb = budgetAfterResidentModels(effectiveBudgetGb(totalMemoryGb, effectiveDevice), opts.otherResidentGb);

  const baseFootprint =
    baseModelFootprintGb != null && Number.isFinite(baseModelFootprintGb) && baseModelFootprintGb > 0
      ? baseModelFootprintGb
      : 0;
  const runtimeOverrideGb = runtimeFootprintForDevice({
    device: effectiveDevice,
    runtimeFootprintGb,
    runtimeFootprintMpsGb,
    runtimeFootprintCudaGb,
    runtimeFootprintCpuGb,
  });
  const modelFootprintGb =
    runtimeOverrideGb != null
      ? runtimeOverrideGb
      : estimateResidentModelGb(baseFootprint, effectiveDevice, repo, ggufFile, engine);

  if (
    !Number.isFinite(width)
    || !Number.isFinite(height)
    || width <= 0
    || height <= 0
  ) {
    return {
      riskLevel: "safe",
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

  const fit = usableFit(opts.fit);
  if (fit) {
    const recommended = parseRecommendedImageResolution(opts.recommendedResolution);
    const workingGb = (w: number, h: number) => estimateActivationGb(w, h, effectiveDevice, engine, fit.needGb);
    const growthGb = fit.systemMemory ? 0 : Math.max(0, workingGb(width, height) - workingGb(recommended.width, recommended.height));
    const freeGb = budgetAfterResidentModels(fit.usableGb, fit.systemMemory ? null : opts.otherResidentGb);
    const judged = judgeByFit(fit, growthGb, freeGb);
    return {
      riskLevel: judged.riskLevel,
      estimatedPeakGb: judged.peakGb,
      modelFootprintGb: fit.needGb,
      deviceMemoryGb: totalMemoryGb,
      exceedsDevice: judged.peakGb > freeGb,
      cannotRun: Boolean(fit.overTotal),
      effectiveDevice,
      effectiveDeviceWasInferred,
      cardMemoryUnknown,
      reason: fitReason(fit, judged, freeGb),
      suggestion: judged.riskLevel !== "safe" && growthGb > 0 && !judged.modelTooLarge
        ? { ...recommended, label: `${recommended.width}×${recommended.height}` }
        : null,
    };
  }

  const attentionPeakGb = estimateActivationGb(width, height, effectiveDevice, engine, modelFootprintGb);
  const estimatedPeakGb = modelFootprintGb + attentionPeakGb;

  const { caution: cautionRatio, danger: dangerRatio } = riskRatios(effectiveDevice);
  const ratio = estimatedPeakGb / budgetGb;
  const exceedsDevice = estimatedPeakGb > budgetGb;
  const riskLevel: ImageGenerationRiskLevel =
    ratio >= dangerRatio ? "danger" : ratio >= cautionRatio ? "caution" : "safe";

  if (riskLevel === "safe") {
    return {
      riskLevel,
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

  // Model-alone-too-big short-circuit: same logic as video, no resolution
  // suggestion can recover when the weights/text encoders are the pressure
  // point. Threshold against the comfort band so we do not return bogus
  // "try smaller pixels" suggestions for a model-heavy warning.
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
    };
    const reason =
      riskLevel === "danger"
        ? modelFootprintGb > budgetGb
          ? i18next.t("imageStudio.safety.reasonDangerOver", {
              ns: "studio",
              ...reasonVars,
              defaultValue: "The model needs ~{model} GB just to hold its weights + text encoder. On {platform} with {total} GB total, the estimated working set is ~{working} GB, so the model alone is already over that. Even small images would likely crash the backend. Try a smaller model (SD 1.5 is ~4 GB, SDXL ~13 GB) or a machine with more memory.",
            })
          : i18next.t("imageStudio.safety.reasonDangerNear", {
              ns: "studio",
              ...reasonVars,
              defaultValue: "The model needs ~{model} GB just to hold its weights + text encoder, and this run peaks around ~{peak} GB. On {platform} with {total} GB total, that is above the high-risk threshold (~{highRisk} GB) and close to the estimated working set (~{working} GB). Generation is likely to crash the backend; lower the resolution or choose a smaller model.",
            })
        : i18next.t("imageStudio.safety.reasonCaution", {
            ns: "studio",
            ...reasonVars,
            defaultValue: "The model needs ~{model} GB just to hold its weights + text encoder. On {platform} with {total} GB total, that is above the conservative comfort target (~{comfort} GB) but below the estimated working set (~{working} GB). Generation may run slowly or fail; lower the resolution if it becomes unstable.",
          });
    return {
      riskLevel,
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

  // Suggestion loop — shrink width/height in 64-px steps (divisible-by-8 is
  // the pipeline requirement; 64 is a safer multiple that also keeps the
  // aspect ratio close to the user's intent). Cap iterations so a tiny
  // budget doesn't loop forever.
  const safeRatioTarget = cautionRatio * 0.7;
  let suggestedWidth = width;
  let suggestedHeight = height;
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const peak = modelFootprintGb
      + estimateActivationGb(suggestedWidth, suggestedHeight, effectiveDevice, engine, modelFootprintGb);
    if (peak / budgetGb < safeRatioTarget) break;
    if (suggestedWidth > 512 || suggestedHeight > 512) {
      suggestedWidth = Math.max(512, Math.floor((suggestedWidth * 0.75) / 64) * 64);
      suggestedHeight = Math.max(512, Math.floor((suggestedHeight * 0.75) / 64) * 64);
    } else {
      break;
    }
  }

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
    estimatedPeakGb,
    modelFootprintGb,
    deviceMemoryGb: totalMemoryGb,
    exceedsDevice,
    effectiveDevice,
    effectiveDeviceWasInferred,
    cardMemoryUnknown,
    reason,
    suggestion: {
      width: suggestedWidth,
      height: suggestedHeight,
      label: `${suggestedWidth}×${suggestedHeight}`,
    },
  };
}
