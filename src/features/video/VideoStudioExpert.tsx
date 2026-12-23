/**
 * The Video Studio's "Expert" group (D0175): the numbers behind a render. The settings this
 * computer is known to run well, the quality presets with the step count they set, guidance, the
 * 4-bit and memory switches, the speed-ups that can be installed, and the diffusion cache. Each
 * control shows only for a model and a computer that have it.
 */
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { MediaStudioBoosters } from "../../components/MediaStudioBoosters";
import { RecommendedSettingsPanel } from "../../components/RecommendedSettingsPanel";
import { recommendationRows } from "../../components/recommendedSettings";
import { IMAGE_CACHE_STRATEGIES } from "../../constants";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { VideoStudioExpertCache } from "./VideoStudioExpertCache";
import { FALLBACK_STEP_PRESETS, QUALITY_PRESET_LABELS, displayNumber, onNumericBlur, onNumericChange } from "./videoStudioConstants";
import { offeredStepPresets } from "../../utils/stepPresets";
import type { VideoStudioTabProps } from "./videoStudioProps";

export function VideoStudioExpert({ p, m }: { p: VideoStudioTabProps; m: VideoStudioModel }) {
  const { t } = useTranslation("studio");
  const {
    selectedVideoVariant,
    videoBusy,
    videoSteps,
    onVideoStepsChange,
    videoGuidance,
    onVideoGuidanceChange,
    videoUseNf4,
    onVideoUseNf4Change,
    videoEnableLtxRefiner,
    onVideoEnableLtxRefinerChange,
    videoCfgDecay,
    onVideoCfgDecayChange,
    videoPreviewVae,
    onVideoPreviewVaeChange,
    videoFp8LayerwiseCasting,
    onVideoFp8LayerwiseCastingChange,
    onVideoFastPreviewChange,
    onSelectedVideoModelIdChange,
  } = p;
  const {
    fixedSampler,
    fixedSteps,
    fastPreviewSibling,
    fastPreviewActive,
    showCudaControls,
    showNf4,
    isLtx2DistilledVariant,
    ltx2DevSibling,
    recommendationAppliers,
    recommendationCurrent,
  } = m;
  // Said once: the panel lists what this computer runs best only while a setting differs from it.
  const recommendationPending = recommendationRows(
    selectedVideoVariant?.availableLocally ? selectedVideoVariant.recommendedSettings : null,
    recommendationAppliers,
    recommendationCurrent,
  ).some((row) => !row.inUse);

  return (
    <>
      {selectedVideoVariant?.availableLocally && recommendationPending ? (
        <RecommendedSettingsPanel
          recommendation={selectedVideoVariant.recommendedSettings}
          appliers={recommendationAppliers}
          current={recommendationCurrent}
          labelFor={(kind, id) =>
            kind === "cacheStrategy"
              ? t(`videoStudio.cacheStrategies.${id}.label`, {
                  defaultValue: IMAGE_CACHE_STRATEGIES.find((strategy) => strategy.id === id)?.label ?? id,
                })
              : id
          }
          disabled={videoBusy}
        />
      ) : null}

      {fastPreviewSibling ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={fastPreviewActive}
            onChange={(event) => onVideoFastPreviewChange(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.fastPreview.label", { defaultValue: "Fast preview" })}</strong>
            {" · "}
            {t("videoStudio.fastPreview.via", { defaultValue: "via" })}
            {" "}
            <span className="muted-text">{fastPreviewSibling.name}</span>
            <InfoTooltip
              text={t("videoStudio.fastPreview.tooltip", {
                defaultValue:
                  "Renders this generation through {sibling} instead of {parent} using the same prompt + seed. Distilled fixed-step sampler — typically 6–9× faster than the full quality dev render. Untick when you want the dev variant's full quality.",
                sibling: fastPreviewSibling.name,
                parent: selectedVideoVariant?.name ?? t("videoStudio.fastPreview.devVariantFallback", { defaultValue: "the dev variant" }),
              })}
            />
          </span>
        </label>
      ) : null}

      {isLtx2DistilledVariant ? (
        <div className="callout quiet video-model-note" role="note">
          <p>
            <strong>{t("videoStudio.ltx2Distilled.title", {
              defaultValue: "LTX-2 distilled is the fast sampler.",
            })}</strong>
            {" "}
            {t("videoStudio.ltx2Distilled.body", {
              defaultValue:
                "mlx-video runs it as fixed 8+3 denoise passes with CFG disabled, so the Steps and Guidance controls do not improve this variant. Use a dev variant for quality comparisons against the reference defaults.",
            })}
          </p>
          {ltx2DevSibling ? (
            <div className="button-row">
              <button
                className="secondary-button"
                type="button"
                onClick={() => onSelectedVideoModelIdChange(ltx2DevSibling.id)}
                disabled={videoBusy}
              >
                {t("videoStudio.ltx2Distilled.switchTo", {
                  defaultValue: "Switch to {name}",
                  name: ltx2DevSibling.name,
                })}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}

      {!fixedSteps ? (
        <div className="preset-row">
          <span className="preset-row-label">
            {t("video.qualityPreset", { defaultValue: "Quality preset" })}
            <InfoTooltip text={t("videoStudio.qualityPreset.tooltip", {
              defaultValue:
                "Sets the denoising step count. More steps = sharper frames + longer generation time. Frame count (clip length) and guidance stay as set — presets don't touch them.",
            })} />
          </span>
          {offeredStepPresets(selectedVideoVariant?.stepPresets ?? FALLBACK_STEP_PRESETS).map((preset) => {
            const { key, label } = QUALITY_PRESET_LABELS[preset.id];
            const active = videoSteps === preset.steps;
            return (
              <button
                key={key}
                type="button"
                className={`preset-pill ${active ? "active" : ""}`.trim()}
                onClick={() => {
                  onVideoStepsChange(preset.steps);
                }}
              >
                <span className="preset-pill-label">{t(`videoStudio.quality.${key}.label`, { defaultValue: label })}</span>
                <span className="preset-pill-sub">
                  {t("video.modal.stepsCount", { defaultValue: "{count, plural, one {# step} other {# steps}}", count: preset.steps })}
                </span>
              </button>
            );
          })}
        </div>
      ) : null}

      <div className="field-grid image-field-grid">
        {!fixedSteps ? (
          <label>
            <span className="inline-label-text">
              {t("videoStudio.fields.steps", { defaultValue: "Steps" })}
              <InfoTooltip text={t("videoStudio.fields.stepsTooltip", {
                defaultValue:
                  "Denoising steps — how many passes the model makes to clean up noise into an image. More = sharper and more coherent, but linearly slower. Each model starts at the number its makers use.",
              })} />
            </span>
            <div className="slider-number-row">
              <input
                type="range"
                min={1}
                max={100}
                step={1}
                value={Number.isFinite(videoSteps) ? videoSteps : 30}
                onChange={(event) => onVideoStepsChange(Number(event.target.value))}
              />
              <input
                className="text-input"
                type="number"
                min={1}
                max={100}
                aria-label={t("videoStudio.fields.steps", { defaultValue: "Steps" })}
                value={displayNumber(videoSteps)}
                onChange={(event) => onNumericChange(event, onVideoStepsChange)}
                onBlur={() => onNumericBlur(videoSteps, onVideoStepsChange, 30)}
              />
            </div>
          </label>
        ) : null}
        {!fixedSteps ? (
          <label>
            <span className="inline-label-text">
              {t("videoStudio.fields.guidance", { defaultValue: "Guidance" })}
              <InfoTooltip text={t("videoStudio.fields.guidanceTooltip", {
                defaultValue:
                  "How strongly the model follows your prompt. Too low = ignores the prompt; too high = rigid or distorted output. Recommended: LTX-Video ≈ 3, Wan ≈ 5, HunyuanVideo ≈ 6. The prompt's 'negative' direction comes from the Negative prompt above.",
              })} />
            </span>
            <div className="slider-number-row">
              <input
                type="range"
                min={1}
                max={15}
                step={0.5}
                value={Number.isFinite(videoGuidance) ? videoGuidance : 5}
                onChange={(event) => onVideoGuidanceChange(Number(event.target.value))}
              />
              <input
                className="text-input"
                type="number"
                min={1}
                max={20}
                step={0.5}
                aria-label={t("videoStudio.fields.guidance", { defaultValue: "Guidance" })}
                value={displayNumber(videoGuidance)}
                onChange={(event) => onNumericChange(event, onVideoGuidanceChange)}
                onBlur={() => onNumericBlur(videoGuidance, onVideoGuidanceChange, 5)}
              />
            </div>
            {selectedVideoVariant?.repo === "Lightricks/LTX-Video" && videoGuidance > 4 ? (
              <p className="caution-text" role="alert">
                {t("videoStudio.fields.guidanceLtxWarning", {
                  defaultValue:
                    "LTX-Video is a flow-matching model — CFG above ~3.5 over-saturates and produces blurred / rainbow output. Lower to 3 for the cleanest results.",
                })}
              </p>
            ) : null}
          </label>
        ) : null}
      </div>

      {selectedVideoVariant?.repo === "Lightricks/LTX-Video" ? (
        <p className="muted-text">
          {t("videoStudio.ltxAutoTuneNote", {
            defaultValue:
              "Backend auto-tunes LTX decode parameters (frame_rate as model conditioning, decode_timestep, decode_noise_scale, guidance_rescale) to the Lightricks reference defaults — no extra sliders needed.",
          })}
        </p>
      ) : null}

      {showNf4 ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={videoUseNf4}
            onChange={(event) => onVideoUseNf4Change(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.toggles.nf4.label", { defaultValue: "4-bit (NF4)" })}</strong>
            <InfoTooltip text={t("videoStudio.toggles.nf4.tooltip", {
              defaultValue:
                "bitsandbytes 4-bit weight quantization for the video DiT transformer. Fits Wan 2.1 14B in <24 GB VRAM with negligible quality loss. CUDA only — bitsandbytes ships no Metal kernels, so the toggle is ignored on macOS (MPS) and CPU. Stacks with First Block Cache for additional wall-time win.",
            })} />
          </span>
        </label>
      ) : null}

      {selectedVideoVariant?.repo === "Lightricks/LTX-Video" ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={videoEnableLtxRefiner}
            onChange={(event) => onVideoEnableLtxRefinerChange(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.toggles.ltxRefiner.label", {
              defaultValue: "LTX two-stage spatial upscale",
            })}</strong>
            <InfoTooltip text={t("videoStudio.toggles.ltxRefiner.tooltip", {
              defaultValue:
                "Renders the base sample at the requested resolution, then refines through Lightricks/LTX-Video-0.9.5-spatial-upscaler at 2× spatial resolution. Frame budget grows ~1.5×. Sharper micro-detail and cleaner motion edges; off by default because the wall-time hit is real.",
            })} />
          </span>
        </label>
      ) : null}

      {!fixedSampler ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={videoCfgDecay}
            onChange={(event) => onVideoCfgDecayChange(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.toggles.cfgDecay.label", { defaultValue: "CFG decay" })}</strong>
            <InfoTooltip text={t("videoStudio.toggles.cfgDecay.tooltip", {
              defaultValue:
                "Linearly drops guidance_scale from your slider value at step 0 toward 1.5 (the floor that keeps classifier-free guidance enabled end-to-end) at the final step. Flow-match video models (Wan, LTX, HunyuanVideo) oversaturate when CFG stays high throughout sampling; decay lets early steps lock semantics and late steps preserve fine detail. Default on for video — the runtime gates non-flow-match repos automatically.",
            })} />
          </span>
        </label>
      ) : null}

      {/*
        FU-018: TAESD/TAEHV preview-decode VAE swap. Off by
        default — video users typically want full fidelity.
        Backend maps the loaded repo to the matching tiny VAE
        (taew2_2 for Wan, taeltx2_3_wide for LTX, taehv1_5 for
        HunyuanVideo, taecogvideox / taemochi for the others);
        unmapped repos no-op silently.
      */}
      {!fixedSampler ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={videoPreviewVae}
            onChange={(event) => onVideoPreviewVaeChange(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.toggles.previewVae.label", { defaultValue: "Preview VAE" })}</strong>
            <InfoTooltip text={t("videoStudio.toggles.previewVae.tooltip", {
              defaultValue:
                "Swaps the full VAE for the matching tiny VAE (madebyollin/taew2_2 for Wan, taeltx2_3_wide for LTX, taehv1_5 for HunyuanVideo, taecogvideox / taemochi for the others) so each step decodes in a fraction of the wall-time. Trades final fidelity for iteration speed. Off by default; backend silently no-ops on repos without a mapped tiny VAE.",
            })} />
          </span>
        </label>
      ) : null}

      {/*
        FU-024: FP8 layerwise casting on CUDA SM 8.9+ (Ada / Hopper /
        Blackwell). Halves transformer VRAM with negligible quality
        drift. Hidden entirely on Apple Silicon — there's no CUDA
        path so the toggle would be unreachable. Still rendered on
        Linux / Windows where the user may or may not have an Ada+
        GPU; backend silently skips on pre-Ada hardware.
      */}
      {showCudaControls ? (
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={videoFp8LayerwiseCasting}
            onChange={(event) => onVideoFp8LayerwiseCastingChange(event.target.checked)}
          />
          <span>
            <strong>{t("videoStudio.toggles.fp8Layerwise.label", { defaultValue: "FP8 layerwise (CUDA Ada+)" })}</strong>
            <InfoTooltip text={t("videoStudio.toggles.fp8Layerwise.tooltip", {
              defaultValue:
                "diffusers' enable_layerwise_casting. Family-correct dtype: E5M2 for HunyuanVideo, E4M3 for Wan / LTX / FLUX / Qwen-Image. Backend checks GPU compute capability before applying — pre-Ada GPUs lack hardware fp8 and skip with a runtimeNote. Best stacked with the GGUF or Nunchaku quant paths for the smallest VRAM footprint.",
            })} />
          </span>
        </label>
      ) : null}

      <VideoStudioExpertCache p={p} m={m} />

      {m.selectedVideoRuntimeStatus.realGenerationAvailable ? (
        <MediaStudioBoosters selectedVariant={selectedVideoVariant ?? null} nativeBackends={p.nativeBackends} hostSystem={p.hostSystem} />
      ) : null}
    </>
  );
}
