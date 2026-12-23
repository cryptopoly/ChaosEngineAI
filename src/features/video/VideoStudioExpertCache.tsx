/**
 * The diffusion cache and the STG scale of the Video Studio's Expert group: the two controls that
 * depend on which engine renders the model (diffusers hooks, or the mlx-video subprocess).
 */
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { VIDEO_CACHE_STRATEGY_DEFAULT_THRESH } from "../../constants";
import type { VideoCacheStrategyId } from "../../types";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { displayNumber } from "./videoStudioConstants";
import type { VideoStudioTabProps } from "./videoStudioProps";

export function VideoStudioExpertCache({ p, m }: { p: VideoStudioTabProps; m: VideoStudioModel }) {
  const { t } = useTranslation("studio");
  const {
    videoCacheStrategy,
    onVideoCacheStrategyChange,
    videoCacheRelL1Thresh,
    onVideoCacheRelL1ThreshChange,
    videoStgScale,
    onVideoStgScaleChange,
  } = p;
  const { fixedSampler, isMlxVideoSubprocessPath, isWanRepo, availableCacheStrategies, isMlxVideoVariant, isLtx2DistilledVariant } = m;

  return (
    <>
      {/*
        FU-015: diffusion cache strategy. First Block Cache works
        on every diffusers DiT pipeline (Wan / LTX / Hunyuan /
        Mochi / CogVideoX) regardless of platform — macOS (MPS),
        Windows (CUDA), Linux (CUDA / CPU). Hidden when the
        placeholder engine is active (no transformer to attach to)
        but otherwise always available. The mlx-video LTX-2
        subprocess path ignores the field because cache hooks
        attach to the diffusers transformer; the backend swallows
        the no-op silently.
      */}
      {!fixedSampler ? (
        <div className="control-stack">
          <span className="eyebrow">
            {t("videoStudio.diffusionCache.label", { defaultValue: "Diffusion cache" })}
            <InfoTooltip text={t("videoStudio.diffusionCache.tooltip", {
              defaultValue:
                "Speed up generation by reusing transformer block outputs between similar timesteps. First Block Cache works on every DiT pipeline (Wan, LTX, Hunyuan, CogVideoX, Mochi) on macOS / Windows / Linux. TeaCache only applies to FLUX-family video models (Hunyuan / LTX / CogVideoX / Mochi) — hidden for Wan because the upstream patch targets a different transformer layout. The mlx-video LTX-2 subprocess path renders outside the diffusers hook system, so caching is unavailable there.",
            })} />
          </span>
          <select
            className="text-input"
            aria-label={t("videoStudio.diffusionCache.label", { defaultValue: "Diffusion cache" })}
            value={videoCacheStrategy}
            onChange={(event) =>
              onVideoCacheStrategyChange(event.target.value as VideoCacheStrategyId)
            }
            disabled={isMlxVideoSubprocessPath}
          >
            {availableCacheStrategies.map((strategy) => (
              <option key={strategy.id} value={strategy.id}>
                {t(`videoStudio.cacheStrategies.${strategy.id}.label`, { defaultValue: strategy.label })}
                {" · "}
                {t(`videoStudio.cacheStrategies.${strategy.id}.hint`, { defaultValue: strategy.hint })}
              </option>
            ))}
          </select>
          {isMlxVideoSubprocessPath ? (
            <span className="muted-text" style={{ fontSize: 11 }}>
              {t("videoStudio.diffusionCache.mlxSubprocessNote", {
                defaultValue:
                  "mlx-video LTX-2 runs as a subprocess outside the diffusers hook system — caching strategies are not available here. Switch to a diffusers Wan / LTX / Hunyuan variant to use First Block Cache.",
              })}
            </span>
          ) : null}
          {isWanRepo ? (
            <span className="muted-text" style={{ fontSize: 11 }}>
              {t("videoStudio.diffusionCache.wanNote", {
                defaultValue:
                  "TeaCache hidden for Wan — its calibration tables target a different transformer layout. First Block Cache covers Wan via the diffusers 0.36 generic hook.",
              })}
            </span>
          ) : null}
          {videoCacheStrategy !== "none" ? (
            <label className="control-stack-inline">
              <span className="muted-text">
                {t("videoStudio.diffusionCache.threshold", {
                  defaultValue: "Threshold ({value})",
                  value: videoCacheRelL1Thresh ??
                    VIDEO_CACHE_STRATEGY_DEFAULT_THRESH[videoCacheStrategy],
                })}
                <InfoTooltip text={t("videoStudio.diffusionCache.thresholdTooltip", {
                  defaultValue:
                    "Lower = stricter (less speedup, less quality drift). Higher = more aggressive caching. Video DiTs are more sensitive to drift than image DiTs, so the default is tighter (0.08 vs 0.12).",
                })} />
              </span>
              <input
                className="text-input"
                type="number"
                min={0.01}
                max={0.6}
                step={0.01}
                value={
                  videoCacheRelL1Thresh ??
                  VIDEO_CACHE_STRATEGY_DEFAULT_THRESH[videoCacheStrategy]
                }
                onChange={(event) => {
                  const value = Number(event.target.value);
                  onVideoCacheRelL1ThreshChange(
                    Number.isFinite(value) && value > 0 ? value : null,
                  );
                }}
              />
            </label>
          ) : null}
        </div>
      ) : null}

      {/*
        STG (Spatial-Temporal Guidance) — mlx-video LTX-2 only. Adds
        a perturbed forward pass per sampler step (skipping the
        final transformer blocks) that the backend mixes in to
        reduce object breakup / chroma drift. 1.0 = upstream's
        recommended quality default; 0.0 disables the perturbed
        pass, freeing ~33 % wall time per step on dev pipelines.
        Distilled pipelines run a fixed sampler that ignores the
        value; we still expose the slider on distilled so users see
        the cost they would pay if they switched. Hidden entirely
        for non-LTX-2 variants since other runtimes do not consume
        the flag.
      */}
      {isMlxVideoVariant ? (
        <label>
          <span className="inline-label-text">
            {t("videoStudio.stgScale.label", { defaultValue: "STG scale" })}
            <InfoTooltip text={t("videoStudio.stgScale.tooltip", {
              defaultValue:
                "Spatial-Temporal Guidance. Adds an extra perturbed forward pass per sampler step on the LTX-2 dev MLX path to reduce object breakup and chroma drift. 1.0 matches upstream's recommended default; 0.0 disables for ~33% faster dev runs at a mild quality cost. Distilled pipelines run a fixed sampler and ignore the value.",
            })} />
          </span>
          <div className="slider-number-row">
            <input
              type="range"
              min={0}
              max={3}
              step={0.1}
              value={Number.isFinite(videoStgScale) ? videoStgScale : 1}
              onChange={(event) => onVideoStgScaleChange(Number(event.target.value))}
              disabled={isLtx2DistilledVariant}
            />
            <input
              className="text-input"
              type="number"
              min={0}
              max={3}
              step={0.1}
              aria-label={t("videoStudio.stgScale.label", { defaultValue: "STG scale" })}
              value={displayNumber(videoStgScale)}
              onChange={(event) => {
                const parsed = Number(event.target.value);
                if (Number.isFinite(parsed)) {
                  onVideoStgScaleChange(Math.max(0, Math.min(3, parsed)));
                }
              }}
              disabled={isLtx2DistilledVariant}
            />
          </div>
          {isLtx2DistilledVariant ? (
            <span className="muted-text" style={{ fontSize: 11 }}>
              {t("videoStudio.stgScale.distilledNote", {
                defaultValue: "Distilled pipelines run a fixed sampler — STG is ignored. Switch to a dev variant to use this knob.",
              })}
            </span>
          ) : null}
        </label>
      ) : null}
    </>
  );
}
