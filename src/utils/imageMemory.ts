/** What a picture takes: the estimate of the Models page, and the check of Image Studio before a run. */
import i18next from "i18next";
import type { ImageModelVariant } from "../types";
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

export interface ImageDiscoverMemoryEstimate {
  estimatedPeakGb: number;
  modelFootprintGb: number;
  resolutionLabel: string;
  label: string;
  title: string;
}

export { sizeForMemoryEstimate as imageVariantSizeForMemoryEstimate };

const recommendedImageSize = (value: string | null | undefined) => parseResolution(value, { width: 1024, height: 1024 });

export function imageDiscoverMemoryEstimate(variant: ImageModelVariant): ImageDiscoverMemoryEstimate | null {
  const baseModelFootprintGb = sizeForMemoryEstimate(variant);
  if (!(baseModelFootprintGb > 0)) return null;

  const { width, height } = recommendedImageSize(variant.recommendedResolution);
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
    label: `~${formatGb(estimatedPeakGb)} @ ${resolutionLabel}`,
    title: i18next.t("studio:memoryCheck.estimateImage", {
      defaultValue: "Estimated peak RAM/VRAM at {size}. Includes model/text encoder residency (~{model}) plus a resolution-dependent attention estimate. Actual usage varies by runtime and device.",
      size: resolutionLabel,
      model: formatGb(safety.modelFootprintGb),
    }),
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

export interface ImageGenerationSafety {
  riskLevel: GenerationRiskLevel;
  estimatedPeakGb: number;
  modelFootprintGb: number;
  deviceMemoryGb: number;
  exceedsDevice: boolean;
  /** The model takes more than all the memory of this computer, at any size: "Run anyway" is not offered, the backend refuses it too. */
  cannotRun?: boolean;
  /** Held back at danger level though it takes no more than a model can use here. */
  onlyJust?: boolean;
  effectiveDevice: EffectiveDevice;
  effectiveDeviceWasInferred: boolean;
  cardMemoryUnknown: boolean;
  reason: string | null;
  suggestion: { width: number; height: number; label: string } | null;
}

// Attention slab multiplier — same rationale as video, smaller constant
// because image transformers cluster around 8-16 heads per block rather
// than the 16-32 video models use, and there's no temporal term fighting
// the budget. This keeps 1024px FLUX on a 64 GB MPS machine clear while
// still flagging 2K FLUX where attention starts competing with weights.
const IMAGE_HEAD_SLAB_MULTIPLIER = 4;

function bytesPerElement(device: EffectiveDevice): number {
  return device === "cpu" ? 4 : 2;
}

function effectiveBudgetGb(totalGb: number, device: EffectiveDevice): number {
  if (device === "cuda") return totalGb * 0.9;
  if (device === "mps") return totalGb * 0.75;
  return totalGb * 0.6;
}

function riskRatios(device: EffectiveDevice): { caution: number; danger: number } {
  if (device === "cuda") return { caution: 0.85, danger: 1.0 };
  if (device === "mps") return { caution: 0.8, danger: 0.95 };
  return { caution: 0.75, danger: 0.95 };
}

function estimatePeakAttentionBytes(latentTokens: number, device: EffectiveDevice): number {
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
  device: EffectiveDevice,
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
  device: EffectiveDevice,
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
  return withResidentNote(assessImageGenerationSafetyForBudget(opts), opts);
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

  const judgedFor = runDevice(device);
  let { effectiveDevice } = judgedFor;
  if (engine === "mflux") {
    // MLX runs on the Apple GPU whatever the diffusers device probe says.
    effectiveDevice = "mps";
  } else if (engine === "diffusers" && effectiveDevice === "mps" && runsOnCpuForMps(repo)) {
    // Only the diffusers pipeline sends Qwen-Image to the CPU on a Mac.
    effectiveDevice = "cpu";
  }
  const totalMemoryGb = deviceTotalGb(effectiveDevice, deviceMemoryGb);
  const target = {
    deviceMemoryGb: totalMemoryGb,
    effectiveDevice,
    effectiveDeviceWasInferred: judgedFor.effectiveDeviceWasInferred,
    cardMemoryUnknown: cardMemoryUnknown(effectiveDevice, deviceMemoryGb, opts.fit?.onProcessor),
  };
  const budgetGb = budgetAfterResidentModels(effectiveBudgetGb(totalMemoryGb, effectiveDevice), opts.otherResidentGb);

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
      : estimateResidentModelGb(positiveOrZero(baseModelFootprintGb), effectiveDevice, repo, ggufFile, engine);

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
      ...target,
      exceedsDevice: false,
      reason: null,
      suggestion: null,
    };
  }

  const fit = usableFit(opts.fit);
  if (fit) {
    const recommended = recommendedImageSize(opts.recommendedResolution);
    const workingGb = (w: number, h: number) => estimateActivationGb(w, h, effectiveDevice, engine, fit.needGb);
    const growthGb = fit.systemMemory ? 0 : Math.max(0, workingGb(width, height) - workingGb(recommended.width, recommended.height));
    const freeGb = budgetAfterResidentModels(fit.usableGb, fit.systemMemory ? null : opts.otherResidentGb);
    const judged = judgeByFit(fit, growthGb, freeGb);
    return {
      riskLevel: judged.riskLevel,
      estimatedPeakGb: judged.peakGb,
      modelFootprintGb: fit.needGb,
      ...target,
      exceedsDevice: judged.peakGb > freeGb,
      cannotRun: Boolean(fit.overTotal),
      onlyJust: judged.onlyJust,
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
  const riskLevel: GenerationRiskLevel =
    ratio >= dangerRatio ? "danger" : ratio >= cautionRatio ? "caution" : "safe";

  if (riskLevel === "safe") {
    return {
      riskLevel,
      estimatedPeakGb,
      modelFootprintGb,
      ...target,
      exceedsDevice,
      reason: null,
      suggestion: null,
    };
  }

  // Model-alone-too-big short-circuit: same logic as video, no resolution
  // suggestion can recover when the weights/text encoders are the pressure
  // point. Threshold against the comfort band so we do not return bogus
  // "try smaller pixels" suggestions for a model-heavy warning.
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
      ...target,
      exceedsDevice,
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

  const reason = settingsReason(riskLevel, effectiveDevice, {
    peak: estimatedPeakGb, model: modelFootprintGb, attention: attentionPeakGb, budget: budgetGb, total: totalMemoryGb,
  });

  return {
    riskLevel,
    estimatedPeakGb,
    modelFootprintGb,
    ...target,
    exceedsDevice,
    reason,
    suggestion: {
      width: suggestedWidth,
      height: suggestedHeight,
      label: `${suggestedWidth}×${suggestedHeight}`,
    },
  };
}
