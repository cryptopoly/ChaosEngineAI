/** What a clip takes: the estimate of the Models page, and the check of Video Studio before a run. */
import i18next from "i18next";
import type { VideoModelVariant } from "../types";
import { fitReason, judgeByFit, usableFit, type MemoryFit } from "./fitMemory";
import { formatGb, gbFigure } from "./format";
import {
  budgetAfterResidentModels,
  cardMemoryUnknown,
  deviceName,
  deviceTotalGb,
  parseResolution,
  positiveOrZero,
  runDevice,
  runtimeFootprintForDevice,
  settingsReason,
  sizeForMemoryEstimate,
  withResidentNote,
  type EffectiveDevice,
  type GenerationRiskLevel,
} from "./memoryBudget";

export interface VideoDiscoverMemoryEstimate {
  estimatedPeakGb: number;
  modelFootprintGb: number;
  resolutionLabel: string;
  frameCount: number;
  label: string;
  title: string;
}

const recommendedVideoSize = (value: string | null | undefined) => parseResolution(value, { width: 832, height: 480 });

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
  const baseModelFootprintGb = sizeForMemoryEstimate(variant);
  if (!(baseModelFootprintGb > 0) && !(positiveOrZero(variant.runtimeFootprintGb) > 0)) return null;

  const { width, height } = recommendedVideoSize(variant.recommendedResolution);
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
  const onDiskGb = positiveOrZero(variant.onDiskGb);
  const storageNote = baseModelFootprintGb > 0 && onDiskGb > baseModelFootprintGb * 1.25
    ? ` ${i18next.t("studio:memoryCheck.estimateStorage", {
        defaultValue: "Local storage is {size} because the snapshot can include shared or duplicate components; runtime RAM uses the catalog footprint.",
        size: formatGb(onDiskGb),
      })}`
    : "";
  return {
    estimatedPeakGb,
    modelFootprintGb: safety.modelFootprintGb,
    resolutionLabel,
    frameCount,
    label: `~${formatGb(estimatedPeakGb)} @ ${resolutionLabel}`,
    title: i18next.t("studio:memoryCheck.estimateVideo", {
      defaultValue: "Estimated peak RAM/VRAM at {size} with {frames, plural, one {# frame} other {# frames}}. Includes resident model memory (~{model}) plus a temporal attention estimate. Actual usage varies by runtime, frame count, and device.",
      size: resolutionLabel,
      frames: frameCount,
      model: formatGb(safety.modelFootprintGb),
    }) + storageNote,
  };
}

export interface VideoGenerationSafety {
  riskLevel: GenerationRiskLevel;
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
  /** Held back at danger level though it takes no more than a model can use here. */
  onlyJust?: boolean;
  /** The device bucket actually used for the calculation. When the caller
   * passes ``"mps"``/``"cuda"``/``"cpu"`` we echo it back; when the caller
   * passes null/empty (backend probe failed, sidecar dead) we infer from
   * the host OS — Windows/Linux fall through to "cuda", everything else
   * to "mps". The Studio reads this so the always-visible capacity line
   * doesn't say "Apple Silicon" on a Windows RTX 4090 just because the
   * backend probe never came back. */
  effectiveDevice: EffectiveDevice;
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
function bytesPerElementForDevice(device: EffectiveDevice): number {
  if (device === "cpu") return 4;
  return 2;
}

/** Effective share of total device memory available to attention. The OS,
 * model weights, VAE, text encoder, and diffusers overhead all compete — in
 * practice only ~50% of unified memory on MPS is realistically free for the
 * attention peak. CUDA has a dedicated pool, so we reserve only a small
 * driver/runtime carveout rather than treating 30% of VRAM as unavailable. */
function effectiveMemoryBudgetGb(totalGb: number, device: EffectiveDevice): number {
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
  device: EffectiveDevice,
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
  device: EffectiveDevice,
): number {
  if (!(baseFootprintGb > 0) || !Number.isFinite(baseFootprintGb)) return 0;
  const factor = device === "mps" ? 1.4 : device === "cpu" ? 1.3 : 1.05;
  return baseFootprintGb * factor;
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
  device: EffectiveDevice;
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

function clipLabel(clip: VideoClipSize): string {
  return `${clip.width}×${clip.height} · ${i18next.t("studio:video.modal.framesCount", {
    defaultValue: "{count, plural, one {# frame} other {# frames}}",
    count: clip.numFrames,
  })}`;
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
export function assessVideoGenerationSafety(opts: Parameters<typeof assessVideoGenerationSafetyForBudget>[0]): VideoGenerationSafety {
  return withResidentNote(assessVideoGenerationSafetyForBudget(opts), opts);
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

  const { effectiveDevice, effectiveDeviceWasInferred } = runDevice(device);
  const totalMemoryGb = deviceTotalGb(effectiveDevice, deviceMemoryGb);
  const target = {
    deviceMemoryGb: totalMemoryGb,
    effectiveDevice,
    effectiveDeviceWasInferred,
    cardMemoryUnknown: cardMemoryUnknown(effectiveDevice, deviceMemoryGb, opts.fit?.onProcessor),
  };
  const budgetGb = budgetAfterResidentModels(
    effectiveMemoryBudgetGb(totalMemoryGb, effectiveDevice), opts.otherResidentGb,
  );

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
      ? estimateResidentModelGb(positiveOrZero(baseModelFootprintGb), effectiveDevice)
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
      ...target,
      exceedsDevice: false,
      reason: null,
      suggestion: null,
    };
  }

  const latentTokens = latentTokensOf({ width, height, numFrames });
  // ``ltxGrowthGb`` is the Mac engine's: on a graphics card the distilled LTX rows have a fixed sampler too, and their
  // clips grow like any other there.
  const linearCuda = effectiveDevice === "cuda";
  const activationGb = (tokens: number): number => (
    linearCuda
      ? cudaVideoActivationGb(tokens)
      : opts.skipAttentionEstimate
        ? ltxGrowthGb(tokens)
        : estimatePeakAttentionBytes(tokens, effectiveDevice) / 1024 ** 3
  );
  const judgedFit = usableFit(opts.fit);
  if (judgedFit) {
    const recommended = {
      ...recommendedVideoSize(opts.recommendedResolution),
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
      ...target,
      exceedsDevice: judged.peakGb > freeGb,
      cannotRun: Boolean(fit.overTotal),
      onlyJust: judged.onlyJust,
      reason: fitReason(fit, judged, freeGb),
      suggestion: suggested && {
        ...suggested,
        label: clipLabel(suggested),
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
  const riskLevel: GenerationRiskLevel =
    ratio >= dangerRatio ? "danger" : ratio >= cautionRatio ? "caution" : "safe";

  if (riskLevel === "safe") {
    return {
      riskLevel,
      latentTokens,
      estimatedPeakGb,
      modelFootprintGb,
      ...target,
      exceedsDevice,
      reason: null,
      suggestion: null,
    };
  }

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
      model: gbFigure(modelFootprintGb),
      peak: gbFigure(estimatedPeakGb),
      platform: deviceName(effectiveDevice),
      total: gbFigure(totalMemoryGb),
      working: gbFigure(budgetGb),
      comfort: gbFigure(comfortBudgetGb),
      highRisk: gbFigure(highRiskBudgetGb),
      offloadDevice: effectiveDevice === "cuda" ? "GPU" : i18next.t("studio:memoryCheck.device.other", { defaultValue: "device" }),
    };
    const reason =
      riskLevel === "danger"
        ? modelFootprintGb > budgetGb
          ? i18next.t("videoStudio.safety.reasonDangerOver", {
              ns: "studio",
              ...reasonVars,
              defaultValue: "The model needs ~{model} GB resident at the standard placement, but {platform} with {total} GB total only has ~{working} GB safely available. The app then moves parts of the model between CPU and {offloadDevice} memory at each step, which is several times slower and can still run out of memory. Pick a smaller model or a machine with more memory.",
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
      ...target,
      exceedsDevice,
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

  const reason = settingsReason(riskLevel, effectiveDevice, {
    peak: estimatedPeakGb, model: modelFootprintGb, attention: attentionPeakGb, budget: budgetGb, total: totalMemoryGb,
  });

  return {
    riskLevel,
    latentTokens,
    estimatedPeakGb,
    modelFootprintGb,
    ...target,
    exceedsDevice,
    reason,
    suggestion: {
      ...suggested,
      label: clipLabel(suggested),
    },
  };
}
