/**
 * The Video Studio's "More options" group (D0175): settings many people change sometimes. Frames
 * per second, the exact size and frame count, the seed, the negative prompt, the end image and
 * the vocal for lip sync. Each control shows only for a model that has it.
 */
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { InputImagePicker } from "../../components/InputImagePicker";
import { clampNumFrames } from "../../hooks/videoStateDefaults";
import { LipSyncAudioPicker } from "./LipSyncAudioPicker";
import { useClipPicture, type InputFacts } from "./useClipInputs";
import type { VideoStudioModel } from "./useVideoStudioModel";
import { displayNumber, onNumericChange } from "./videoStudioConstants";
import { MAX_STUDIO_FRAMES, snapSide } from "./videoStudioFit";
import type { VideoStudioTabProps } from "./videoStudioProps";

const MAX_FPS = 60;

export function VideoStudioMoreOptions({ p, m, vocal }: { p: VideoStudioTabProps; m: VideoStudioModel; vocal: InputFacts<number | null> }) {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  const endPicture = useClipPicture(variant?.acceptsEndImage ? p.videoEndImage?.path : null);
  const { videoMaxSide } = m;
  const sideLimit = { maxSide: videoMaxSide, minSide: variant?.minSide };

  return (
    <>
      {/*
        Per-run numbers. Wan 2.1 / LTX defaults at full resolution and step count can exhaust
        Apple Silicon's MPS backend (the attention matrix scales with width x height x frames
        squared), so the exact size and frame count stay within reach.

        A number is limited and rounded to what the chosen model takes when its field is left, never
        while it is typed; the parent hook checks again on generate.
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
            max={MAX_FPS}
            value={displayNumber(p.videoFps)}
            onChange={(event) => onNumericChange(event, p.onVideoFpsChange)}
            onBlur={() => p.onVideoFpsChange(p.videoFps >= 1 ? Math.min(MAX_FPS, Math.round(p.videoFps)) : 24)}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.width", { defaultValue: "Width" })}
            <InfoTooltip text={t("clipsPage.sideTooltip", {
              step: m.videoSizeStep,
              defaultValue: "In pixels. This model takes multiples of {step}: another number is rounded when you leave the field. Larger is sharper, slower and takes more memory.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={256}
            max={videoMaxSide}
            step={m.videoSizeStep}
            value={displayNumber(p.videoWidth)}
            onChange={(event) => onNumericChange(event, p.onVideoWidthChange)}
            onBlur={() => p.onVideoWidthChange(snapSide(p.videoWidth, sideLimit, m.videoSizeStep, 832))}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.height", { defaultValue: "Height" })}
            <InfoTooltip text={t("clipsPage.sideTooltip", {
              step: m.videoSizeStep,
              defaultValue: "In pixels. This model takes multiples of {step}: another number is rounded when you leave the field. Larger is sharper, slower and takes more memory.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={256}
            max={videoMaxSide}
            step={m.videoSizeStep}
            value={displayNumber(p.videoHeight)}
            onChange={(event) => onNumericChange(event, p.onVideoHeightChange)}
            onBlur={() => p.onVideoHeightChange(snapSide(p.videoHeight, sideLimit, m.videoSizeStep, 480))}
          />
        </label>
        <label>
          <span className="inline-label-text">
            {t("videoStudio.fields.frames", { defaultValue: "Frames" })}
            <InfoTooltip text={t("clipsPage.framesTooltip", {
              examples: [2, 3, 4].map((k) => k * (variant?.frameStep ?? 4) + (variant?.frameOffset ?? 1)).join(", "),
              defaultValue: "How many frames to make. This model takes counts such as {examples}: another number is rounded when you leave the field. Clip length in seconds = frames ÷ FPS.",
            })} />
          </span>
          <input
            className="text-input"
            type="number"
            min={variant?.frameOffset || 1}
            max={MAX_STUDIO_FRAMES}
            step={variant?.frameStep ?? 4}
            value={displayNumber(p.videoNumFrames)}
            onChange={(event) => onNumericChange(event, p.onVideoNumFramesChange)}
            onBlur={() => p.onVideoNumFramesChange(clampNumFrames(p.videoNumFrames, variant))}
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

      {!m.fixedSteps ? (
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
          images={p.videoEndImage ? [{ ...p.videoEndImage, previewUrl: p.videoEndImage.previewUrl ?? endPicture.facts?.previewUrl }] : []}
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
          vocal={vocal}
          warm={p.videoRuntimeStatus.loadedModelRepo === variant.repo}
          disabled={p.videoBusy}
        />
      ) : null}
    </>
  );
}
