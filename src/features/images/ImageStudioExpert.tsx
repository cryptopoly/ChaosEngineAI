/**
 * Image Studio, "Expert": steps and guidance (once, with what this computer is recommended to use as a hint),
 * sampler, diffusion cache, the memory switches and the boosters. The fields moved out of ImageStudioTab
 * unchanged; a field the selected model cannot use is not shown.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { IMAGE_CACHE_STRATEGY_DEFAULT_THRESH, IMAGE_SAMPLERS, type imageCacheStrategiesForRepo } from "../../constants";
import type { ImageCacheStrategyId, ImageSamplerId } from "../../types";

export interface ImageStudioExpertProps {
  /** One line saying what is recommended for this computer, with its Use button. */
  recommended?: ReactNode;
  /** Optional speed-ups for the selected model (install buttons). */
  boosters?: ReactNode;
  /** The model's engine sets the step count itself, so there is nothing to choose. */
  fixedSteps: boolean;
  imageSteps: number;
  /** The count that runs: an Align Your Steps sampler has its own. */
  runSteps: number;
  onImageStepsChange: (value: number) => void;
  acceptsGuidance: boolean;
  imageGuidance: number;
  onImageGuidanceChange: (value: number) => void;
  showSampler: boolean;
  imageSampler: ImageSamplerId;
  onImageSamplerChange: (value: ImageSamplerId) => void;
  samplerLabelFor: (id: string) => string;
  samplerHintFor: (id: string) => string;
  showDiffusionCache: boolean;
  availableImageCacheStrategies: ReturnType<typeof imageCacheStrategiesForRepo>;
  imageCacheStrategy: ImageCacheStrategyId;
  onImageCacheStrategyChange: (value: ImageCacheStrategyId) => void;
  cacheStrategyLabelFor: (id: string) => string;
  cacheStrategyHintFor: (id: string) => string;
  imageCacheRelL1Thresh: number | null;
  onImageCacheRelL1ThreshChange: (value: number | null) => void;
  showCfgDecay: boolean;
  imageCfgDecay: boolean;
  onImageCfgDecayChange: (value: boolean) => void;
  showPreviewVae: boolean;
  imagePreviewVae: boolean;
  onImagePreviewVaeChange: (value: boolean) => void;
  showFp8: boolean;
  imageFp8LayerwiseCasting: boolean;
  onImageFp8LayerwiseCastingChange: (value: boolean) => void;
}

const toggleTooltip = (label: string, description: string, detail: string): string => `${label}: ${description} ${detail}`;

export function ImageStudioExpert({
  recommended,
  boosters,
  fixedSteps,
  imageSteps,
  runSteps,
  onImageStepsChange,
  acceptsGuidance,
  imageGuidance,
  onImageGuidanceChange,
  showSampler,
  imageSampler,
  onImageSamplerChange,
  samplerLabelFor,
  samplerHintFor,
  showDiffusionCache,
  availableImageCacheStrategies,
  imageCacheStrategy,
  onImageCacheStrategyChange,
  cacheStrategyLabelFor,
  cacheStrategyHintFor,
  imageCacheRelL1Thresh,
  onImageCacheRelL1ThreshChange,
  showCfgDecay,
  imageCfgDecay,
  onImageCfgDecayChange,
  showPreviewVae,
  imagePreviewVae,
  onImagePreviewVaeChange,
  showFp8,
  imageFp8LayerwiseCasting,
  onImageFp8LayerwiseCastingChange,
}: ImageStudioExpertProps) {
  const { t } = useTranslation("studio");
  return (
    <>
      {recommended}
              <div className="field-grid image-field-grid">
                {fixedSteps ? null : (
                  <label>
                    {t("imageStudio.fields.steps", { defaultValue: "Steps" })}
                    <input
                      className="text-input"
                      type="number"
                      min={1}
                      max={100}
                      value={runSteps}
                      disabled={runSteps !== imageSteps}
                      onChange={(event) => onImageStepsChange(Math.min(100, Math.max(1, Math.round(Number(event.target.value)) || 24)))}
                    />
                  </label>
                )}
                {acceptsGuidance ? (
                  <label>
                    {t("imageStudio.fields.guidance", { defaultValue: "Guidance" })}
                    <input
                      className="text-input"
                      type="number"
                      min={1}
                      max={20}
                      step={0.5}
                      value={imageGuidance}
                      onChange={(event) => onImageGuidanceChange(Number(event.target.value) || 6)}
                    />
                  </label>
                ) : null}
              </div>

              {showSampler ? (
                <div className="control-stack">
                  <span className="eyebrow">
                    {t("image.sampler", { defaultValue: "Sampler" })}
                    <InfoTooltip text={t("imageStudio.sampler.tooltip", {
                      defaultValue:
                        "Scheduler / sampler algorithm used during denoising. ‘Model default’ keeps whatever the pipeline shipped with. AYS DPM++ 2M (SD1.5 / SDXL) uses NVIDIA’s Align Your Steps schedule — wins detail at 7-10 steps where Karras / Euler look soft. Hidden for FLUX, SD3, Qwen-Image, Sana and HiDream — those flow-matching pipelines ship locked schedulers and swapping produces noise.",
                    })} />
                  </span>
                  <select
                    className="text-input"
                    value={imageSampler}
                    onChange={(event) => onImageSamplerChange(event.target.value as ImageSamplerId)}
                  >
                    {IMAGE_SAMPLERS.map((sampler) => (
                      <option key={sampler.id} value={sampler.id}>
                        {samplerLabelFor(sampler.id)} · {samplerHintFor(sampler.id)}
                      </option>
                    ))}
                  </select>
                </div>
              ) : null}

              {/*
                FU-015: diffusion cache strategy. Cross-platform — runs on
                macOS (MPS), Windows (CUDA / DirectML) and Linux (CUDA / CPU)
                because both FBCache and TeaCache attach to the diffusers
                transformer regardless of device. Hidden for the placeholder
                engine and for variants that lack a transformer attribute
                (UNet-based SD1.5/SDXL fall through gracefully on the
                backend with a runtimeNote).
              */}
              {showDiffusionCache ? (
                <div className="control-stack">
                  <span className="eyebrow">
                    {t("image.diffusionCache", { defaultValue: "Diffusion cache" })}
                    <InfoTooltip text={t("imageStudio.diffusionCache.tooltip", {
                      defaultValue:
                        "Speed up generation by reusing transformer block outputs between similar sampling steps. First Block Cache is the cross-platform default and works on every DiT pipeline (FLUX, SD3, Qwen-Image, Sana, HiDream, Z-Image, ERNIE-Image, GLM-Image) on macOS / Windows / Linux — typical 1.5-2× wall-time win at default threshold with imperceptible quality drift. TeaCache only ships calibrated forwards for the FLUX family on the image side — hidden for other DiTs so the dropdown reflects what the backend will actually apply. Hidden entirely for UNet pipelines (SDXL / SD1.5 / SD2) which lack the transformer attachment point.",
                    })} />
                  </span>
                  <select
                    className="text-input"
                    value={imageCacheStrategy}
                    onChange={(event) =>
                      onImageCacheStrategyChange(event.target.value as ImageCacheStrategyId)
                    }
                  >
                    {availableImageCacheStrategies.map((strategy) => (
                      <option key={strategy.id} value={strategy.id}>
                        {cacheStrategyLabelFor(strategy.id)} · {cacheStrategyHintFor(strategy.id)}
                      </option>
                    ))}
                  </select>
                  {availableImageCacheStrategies.length === 2 ? (
                    <span className="muted-text" style={{ fontSize: 11 }}>
                      {t("imageStudio.diffusionCache.teaCacheHidden", {
                        defaultValue:
                          "TeaCache hidden — its image-side calibration only covers the FLUX family. First Block Cache works on every DiT pipeline shipped today (cross-platform).",
                      })}
                    </span>
                  ) : null}
                  {imageCacheStrategy !== "none" ? (
                    <label className="control-stack-inline">
                      <span className="muted-text">
                        {t("imageStudio.diffusionCache.threshold", {
                          defaultValue: "Threshold ({value})",
                          value: imageCacheRelL1Thresh ??
                            IMAGE_CACHE_STRATEGY_DEFAULT_THRESH[imageCacheStrategy],
                        })}
                        <InfoTooltip text={t("imageStudio.diffusionCache.thresholdTooltip", {
                          defaultValue:
                            "Relative L1 distance between consecutive block-cache states. Lower = stricter (less speedup, less drift). Higher = more aggressive caching (more speedup, may shimmer fine detail). Defaults: First Block Cache 0.12, TeaCache 0.4 — both calibrated against the diffusers blog / upstream papers for negligible quality loss on FLUX.1-dev.",
                        })} />
                      </span>
                      <input
                        className="text-input"
                        type="number"
                        min={0.01}
                        max={0.6}
                        step={0.01}
                        value={
                          imageCacheRelL1Thresh ??
                          IMAGE_CACHE_STRATEGY_DEFAULT_THRESH[imageCacheStrategy]
                        }
                        onChange={(event) => {
                          const value = Number(event.target.value);
                          onImageCacheRelL1ThreshChange(
                            Number.isFinite(value) && value > 0 ? value : null,
                          );
                        }}
                      />
                    </label>
                  ) : null}
                </div>
              ) : null}

              {/*
                FU-021: opt-in CFG decay schedule. Applies only to
                flow-match models (FLUX, SD3, Qwen-Image, Sana, HiDream)
                where late-step high CFG drifts toward oversaturation.
                Backend gates non-flow-match repos automatically; we hide
                the toggle for SD1.5/SDXL so the UI matches behaviour.
              */}
              {showCfgDecay ? (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={imageCfgDecay}
                    onChange={(event) => onImageCfgDecayChange(event.target.checked)}
                  />
                  <span>
                    <strong>{t("imageStudio.toggles.cfgDecay.label", { defaultValue: "CFG decay" })}</strong>
                    <InfoTooltip text={toggleTooltip(
                      t("imageStudio.toggles.cfgDecay.label", { defaultValue: "CFG decay" }),
                      t("imageStudio.toggles.cfgDecay.description", {
                        defaultValue:
                          "linearly relax guidance from your slider value toward 1.5 across the schedule. Reduces oversaturation on late steps without changing semantics from early steps. Off by default; backend ignores this on SD1.5 / SDXL.",
                      }),
                      t("imageStudio.toggles.cfgDecay.tooltip", {
                        defaultValue:
                          "Flow-match models (FLUX, SD3, Qwen-Image, Sana, HiDream) tend to ‘burn’ highlights when classifier-free guidance stays high through every step. Decaying lets early steps lock semantics (high CFG) while late steps preserve fine detail (low CFG). Floor stays at 1.5 — dropping to 1.0 mid-schedule swaps the pipeline from 2-batch to 1-batch shape and crashes diffusers. Same shape as the video runtime knob you already use.",
                      }),
                    )} />
                  </span>
                </label>
              ) : null}

              {/*
                FU-018: TAESD preview-decode VAE swap. Off by default —
                image users typically want full fidelity. Backend maps
                the loaded repo to the matching tiny VAE
                (taef1/taef2/taesd3/taesdxl/taesd/taeqwenimage); unmapped
                repos no-op silently.
              */}
              {showPreviewVae ? (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={imagePreviewVae}
                    onChange={(event) => onImagePreviewVaeChange(event.target.checked)}
                  />
                  <span>
                    <strong>{t("imageStudio.toggles.previewVae.label", { defaultValue: "Preview VAE" })}</strong>
                    <InfoTooltip text={toggleTooltip(
                      t("imageStudio.toggles.previewVae.label", { defaultValue: "Preview VAE" }),
                      t("imageStudio.toggles.previewVae.description", {
                        defaultValue:
                          "swap the full VAE for the matching tiny VAE (TAESD / TAEHV) so each step decodes in a fraction of the wall-time. Trades final fidelity for iteration speed. Off by default.",
                      }),
                      t("imageStudio.toggles.previewVae.tooltip", {
                        defaultValue:
                          "Tiny VAEs (madebyollin/taef1, taef2, taesd3, taesdxl, taesd, taeqwenimage) are 1-2 order of magnitude faster than the full VAE but lose some fine-detail fidelity. Best for fast iteration / drafting; flip off when you're ready to ship the final image. Backend silently no-ops on repos without a mapped tiny VAE so you can leave it on without surprises.",
                      }),
                    )} />
                  </span>
                </label>
              ) : null}

              {/*
                FU-024: FP8 layerwise casting on CUDA SM 8.9+ (Ada/Hopper/
                Blackwell). Halves transformer VRAM by storing fp8 weights +
                promoting to bf16 inside the matmul. Hidden entirely on
                Apple Silicon — there's no CUDA path so the toggle would be
                unreachable. Still rendered on Linux / Windows where backend
                checks compute capability + skips on pre-Ada hardware.
              */}
              {showFp8 ? (
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={imageFp8LayerwiseCasting}
                    onChange={(event) => onImageFp8LayerwiseCastingChange(event.target.checked)}
                  />
                  <span>
                    <strong>{t("imageStudio.toggles.fp8Layerwise.label", { defaultValue: "FP8 layerwise (CUDA Ada+)" })}</strong>
                    <InfoTooltip text={toggleTooltip(
                      t("imageStudio.toggles.fp8Layerwise.label", { defaultValue: "FP8 layerwise (CUDA Ada+)" }),
                      t("imageStudio.toggles.fp8Layerwise.description", {
                        defaultValue:
                          "store transformer weights in fp8 + promote to bf16 inside the matmul. Halves VRAM with negligible quality drift on modern GPUs. Apple Silicon / pre-Ada GPUs no-op cleanly.",
                      }),
                      t("imageStudio.toggles.fp8Layerwise.tooltip", {
                        defaultValue:
                          "diffusers' enable_layerwise_casting. Family-correct dtype: E5M2 for HunyuanVideo, E4M3 for FLUX / Wan / Qwen-Image / SD3 / LTX. Backend checks GPU compute capability before applying — pre-Ada (SM <8.9) lacks hardware fp8 and skips with a runtimeNote. Best stacked with Nunchaku INT4 for the smallest footprint.",
                      }),
                    )} />
                  </span>
                </label>
              ) : null}
      {boosters}
    </>
  );
}
