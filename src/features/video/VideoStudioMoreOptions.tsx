/**
 * The Video Studio's "More options" group (D0175): settings many people change sometimes. Frames
 * per second, the exact size and frame count, the seed, the negative prompt, the end image and
 * the vocal for lip sync. Each control shows only for a model that has it.
 */
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { InputImagePicker } from "../../components/InputImagePicker";
import { clampStudioSide } from "../../components/recommendedSettings";
import { LipSyncAudioPicker } from "./LipSyncAudioPicker";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { displayNumber, onNumericBlur, onNumericChange } from "./videoStudioConstants";
import { MAX_STUDIO_FRAMES } from "./videoStudioFit";
import type { VideoStudioTabProps } from "./videoStudioProps";

export function VideoStudioMoreOptions({ p, m }: { p: VideoStudioTabProps; m: VideoStudioModel }) {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  const { videoMaxSide } = m;

  return (
    <>
      {/*
        Per-run numbers. Wan 2.1 / LTX defaults at full resolution and step count can exhaust
        Apple Silicon's MPS backend (the attention matrix scales with width x height x frames
        squared), so the exact size and frame count stay within reach.

        The Frames step is 4 because Wan-family pipelines require (frames - 1) % 4 == 0; the
        parent hook snaps again on generate.
      */}
      <div className="field-grid image-field-grid">
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.fps", { defaultValue: "FPS" })}
            <InfoTooltip text={t("videoStudio.fields.fpsTooltip", {
              defaultValue:
                "Frames per second for playback. 24 is cinematic, 30 is smoother. Doesn't affect generation cost — only how fast the clip plays back.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={1}
            max={60}
            value={displayNumber(p.videoFps)}
            onChange={(event) => onNumericChange(event, p.onVideoFpsChange)}
            onBlur={() => onNumericBlur(p.videoFps, p.onVideoFpsChange, 24)}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.width", { defaultValue: "Width" })}
            <InfoTooltip text={t("videoStudio.fields.widthTooltip", {
              defaultValue:
                "Horizontal resolution in pixels. Must be divisible by 8. Higher = sharper + slower + more VRAM. Try an Aspect ratio preset above for safe values.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={256}
            max={videoMaxSide}
            step={64}
            value={displayNumber(p.videoWidth)}
            onChange={(event) => onNumericChange(event, p.onVideoWidthChange)}
            onBlur={() => p.onVideoWidthChange(clampStudioSide(p.videoWidth, { maxSide: videoMaxSide }, 832))}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.height", { defaultValue: "Height" })}
            <InfoTooltip text={t("videoStudio.fields.heightTooltip", {
              defaultValue:
                "Vertical resolution in pixels. Must be divisible by 8. Higher = sharper + slower + more VRAM. Try an Aspect ratio preset above for safe values.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={256}
            max={videoMaxSide}
            step={64}
            value={displayNumber(p.videoHeight)}
            onChange={(event) => onNumericChange(event, p.onVideoHeightChange)}
            onBlur={() => p.onVideoHeightChange(clampStudioSide(p.videoHeight, { maxSide: videoMaxSide }, 480))}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.frames", { defaultValue: "Frames" })}
            <InfoTooltip text={t("videoStudio.fields.framesTooltip", {
              defaultValue:
                "How many frames to render. Wan / LTX require (frames-1) to be divisible by 4 — valid values are 1, 5, 9, 13, …, 161. Clip length in seconds = Frames ÷ FPS.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={1}
            max={MAX_STUDIO_FRAMES}
            step={4}
            value={displayNumber(p.videoNumFrames)}
            onChange={(event) => onNumericChange(event, p.onVideoNumFramesChange)}
            onBlur={() => onNumericBlur(p.videoNumFrames, p.onVideoNumFramesChange, 33)}
          />
        </label>
      </div>

      <div className="button-row">
        <label className="inline-label video-studio__seed-toggle">
          <input type="checkbox" checked={p.videoUseRandomSeed} onChange={(event) => p.onVideoUseRandomSeedChange(event.target.checked)} />
          {t("videoStudio.fields.randomSeed", { defaultValue: "Random seed" })}
        </label>
        {!p.videoUseRandomSeed ? (
          <input
            className="text-input video-studio__seed"
            type="number"
            value={p.videoSeedInput}
            onChange={(event) => p.onVideoSeedInputChange(event.target.value)}
            placeholder={t("videoStudio.fields.seedPlaceholder", { defaultValue: "Seed (integer)" })}
          />
        ) : null}
      </div>

      {!m.fixedSampler ? (
        <label>
          <span className="inline-label-text">
            {t("video.negativePrompt", { defaultValue: "Negative prompt" })}
            <InfoTooltip text={t("videoStudio.negativePrompt.tooltip", {
              defaultValue:
                "Tells the model what to avoid. A generic prompt is pre-filled and tuned for most video models — clear or edit it if you have a model-specific preference. More specificity usually helps more than it hurts.",
            })} />
          </span>
          <input
            className="text-input"
            type="text"
            value={p.videoNegativePrompt}
            onChange={(event) => p.onVideoNegativePromptChange(event.target.value)}
            placeholder={t("videoStudio.negativePrompt.placeholder", {
              defaultValue: "Optional: things to avoid (low quality, watermark, etc.)",
            })}
          />
        </label>
      ) : null}

      {variant?.acceptsEndImage ? (
        <InputImagePicker
          label={t("inputImage.endLabel")}
          hint={t("inputImage.endHint")}
          images={p.videoEndImage ? [p.videoEndImage] : []}
          max={1}
          onChange={(next) => p.onVideoEndImageChange(next[0] ?? null)}
          gallery={p.imageGallery}
        />
      ) : null}

      {variant?.lipSync && p.videoLipSync && p.onVideoLipSyncChange ? (
        <LipSyncAudioPicker
          block={variant.lipSync}
          value={p.videoLipSync}
          onChange={p.onVideoLipSyncChange}
          numFrames={p.videoNumFrames}
          fps={p.videoFps}
          width={p.videoWidth}
          height={p.videoHeight}
          hasStartImage={Boolean(p.videoStartImage)}
          warm={p.videoRuntimeStatus.loadedModelRepo === variant.repo}
          disabled={p.videoBusy}
        />
      ) : null}
    </>
  );
}
