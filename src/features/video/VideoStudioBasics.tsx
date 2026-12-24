/**
 * What every clip needs, always on screen in the Video Studio: the prompt, the start image in one
 * row, then shape, size and length as tiles. Only tiles the chosen model and this computer can run
 * are offered (D0174); one line says why the list stops where it does.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { InfoTooltip } from "../../components/InfoTooltip";
import { InputImagePicker } from "../../components/InputImagePicker";
import { WordsOnlyNotice } from "../../components/studio/ModelAdvice";
import { recommendedFor } from "../../components/studio/adviceText";
import { PromptLength } from "../../components/studio/PromptLength";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { nearestVideoResolution, VIDEO_ASPECTS, type Aspect } from "../../utils/sizePresets";
import { shapeUse } from "../../utils/shapeUse";
import { useClipPicture } from "./useClipInputs";
import type { VideoStudioModel } from "./useVideoStudioModel";
import type { VideoStudioRun } from "./useVideoStudioRun";
import { APP_MAX_SIDE, isOtherShape, offeredAspects, sizeForPicture, type LengthTile, type Offered } from "./videoStudioFit";
import type { VideoStudioTabProps } from "./videoStudioProps";

/** Shapes shown before "More": the rest are a click away, and shown at once when one of them is in use. */
const COMMON_ASPECTS = 4;

export interface VideoStudioBasicsProps {
  p: VideoStudioTabProps;
  m: VideoStudioModel;
  run: VideoStudioRun;
  sizes: Offered<{ id: string; label: string; sub: string; shortEdge: number }>;
  lengths: { tiles: LengthTile[]; hidden: boolean };
  /** Opens More options, where the exact frame count is typed. */
  onCustomLength: () => void;
}

export function VideoStudioBasics({ p, m, run, sizes, lengths, onCustomLength }: VideoStudioBasicsProps) {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  const [moreShapes, setMoreShapes] = useState(false);
  const shortEdge = nearestVideoResolution(p.videoWidth, p.videoHeight)?.shortEdge ?? Math.min(p.videoWidth, p.videoHeight);
  const aspects = offeredAspects({ shortEdge, limit: m.videoSizeLimit, activeId: m.activeVideoAspect?.id });
  const isCommon = (aspect: Aspect) => VIDEO_ASPECTS.indexOf(aspect) < COMMON_ASPECTS;
  const showAllShapes = moreShapes || (m.activeVideoAspect != null && !isCommon(m.activeVideoAspect));
  const shownAspects = showAllShapes ? aspects : aspects.filter((tile) => isCommon(tile.item));
  const setSize = (size: { width: number; height: number }) => {
    p.onVideoWidthChange(size.width);
    p.onVideoHeightChange(size.height);
  };
  const picture = useClipPicture(variant?.acceptsImageInput ? p.videoStartImage?.path : null);
  const clipSize = { width: p.videoWidth, height: p.videoHeight };
  const otherShape = picture.facts && isOtherShape(picture.facts, clipSize) ? picture.facts : null;
  const ownShape = otherShape && sizeForPicture(otherShape, clipSize, shortEdge, m.videoSizeLimit);
  const framesKnown = Number.isFinite(p.videoNumFrames) && Number.isFinite(p.videoFps) && p.videoFps > 0;
  const activeLength = lengths.tiles.find((tile) => tile.frames === p.videoNumFrames) ?? null;
  const { generationSafety } = run;

  return (
    <>
      <label>
        <span className="prompt-label-row">{t("videoStudio.prompt.label", { defaultValue: "Prompt" })}</span>
        <textarea
          className="text-input"
          rows={3}
          value={p.videoPrompt}
          onChange={(event) => p.onVideoPromptChange(event.target.value)}
          placeholder={t("videoStudio.prompt.placeholder", { defaultValue: "A cinematic drone shot of a misty pine forest at dawn..." })}
        />
        {m.fixedSampler ? (
          <p className="muted-text" role="note">
            {t("videoStudio.prompt.soundHint", {
              defaultValue:
                "This model makes sound too, and the sound follows your prompt. Describe it: footsteps crunching in snow, wind in the trees, a low engine hum.",
            })}
          </p>
        ) : null}
        {variant?.repo === "Lightricks/LTX-Video" && m.hasPrompt && p.videoPrompt.trim().split(/\s+/).length < 25 ? (
          <p className="caution-text" role="note">
            {t("videoStudio.prompt.ltxShortWarning", {
              defaultValue:
                "LTX-Video produces best results with detailed prompts (~50-100 words). Short prompts (\"cartoon llama eating straw\") under-condition the model and tend to drift. Lightricks recommends starting with the action, then adding visual details, lighting, and camera direction.",
            })}
          </p>
        ) : null}
      </label>
      <PromptLength text={p.videoPrompt} />

      {variant?.acceptsImageInput ? (
        <div className="video-studio__start">
          <InputImagePicker
            label={t("inputImage.startLabel")}
            images={p.videoStartImage ? [{ ...p.videoStartImage, previewUrl: p.videoStartImage.previewUrl ?? picture.facts?.previewUrl }] : []}
            max={1}
            onChange={(next) => p.onVideoStartImageChange(next[0] ?? null)}
            gallery={p.imageGallery}
          />
          {picture.problem ? <p className="caution-text" role="alert">{picture.problem}</p> : null}
          {otherShape ? (
            <p className="caution-text video-studio__other-shape" role="note">
              {t("clipsPage.otherShape", {
                picture: `${otherShape.width} × ${otherShape.height}`,
                clip: `${p.videoWidth} × ${p.videoHeight}`,
                defaultValue: "The picture ({picture}) has another shape than the clip ({clip}), so parts of it can be cut off.",
              })}{" "}
              {ownShape ? (
                <button type="button" className="secondary-button small-button" disabled={p.videoBusy} onClick={() => setSize(ownShape)}>
                  {t("clipsPage.useShape", { size: `${ownShape.width} × ${ownShape.height}`, defaultValue: "Use the picture's shape ({size})" })}
                </button>
              ) : null}
            </p>
          ) : null}
        </div>
      ) : variant && p.videoStartImage ? (
        <WordsOnlyNotice
          model={variant.name}
          about="start"
          recommended={recommendedFor(p.videoCatalog.flatMap((family) => family.variants), "clip-from-picture")}
          onSwitch={p.onSelectedVideoModelIdChange}
          onGet={() => p.onActiveTabChange(modelsPageRequest("video", "available"))}
          onRemove={() => p.onVideoStartImageChange(null)}
        />
      ) : null}
      {variant && p.videoEndImage && !variant.acceptsEndImage ? (
        // The end picture is set under More options for a model that takes one, and stays when the model changes.
        <p className="caution-text video-studio__end-left-out" role="note">
          {t("advice.endLeftOut", { model: variant.name, defaultValue: "{model} cannot end a clip on a picture, so your end picture is left out." })}{" "}
          <button type="button" className="secondary-button small-button" onClick={() => p.onVideoEndImageChange(null)}>
            {t("advice.removeEndPicture", { defaultValue: "Remove the end picture" })}
          </button>
        </p>
      ) : null}

      <div className="video-studio__tiles">
        <div className="preset-row" role="group" aria-label={t("sizePresets.aspect")}>
          <span className="preset-row-label">{t("sizePresets.aspect")}</span>
          {shownAspects.map((tile) => {
            // The shape changes, the resolution stays: the size comes from the same short edge.
            const size = { width: tile.width, height: tile.height };
            const active = m.activeVideoAspect?.id === tile.item.id;
            return (
              <button
                key={tile.item.id}
                type="button"
                className={`preset-pill ${active ? "active" : ""}`.trim()}
                aria-pressed={active}
                title={[shapeUse(t, tile.item.id), `${size.width} x ${size.height}`].filter(Boolean).join(" · ")}
                onClick={() => setSize(size)}
              >
                <span className="preset-pill-label">{tile.item.label}</span>
              </button>
            );
          })}
          {!showAllShapes && aspects.some((tile) => !isCommon(tile.item)) ? (
            <button type="button" className="preset-pill" aria-expanded={false} onClick={() => setMoreShapes(true)}>
              <span className="preset-pill-label">{t("videoStudio.tiles.moreShapes", { defaultValue: "More" })}</span>
            </button>
          ) : null}
        </div>

        <div className="preset-row" role="group" aria-label={t("sizePresets.resolution")}>
          <span className="preset-row-label">
            {t("sizePresets.resolution")}
            <InfoTooltip text={t("videoStudio.tiles.sizeTooltip", {
              defaultValue:
                "Sets the width and height from a common name such as HD, in the shape chosen beside it. Only sizes this model can make on this computer are listed. Type any other size under More options.",
            })} />
          </span>
          {sizes.tiles.map((tile) => {
            const active = m.activeVideoResolution?.id === tile.item.id;
            return (
              <button
                key={tile.item.id}
                type="button"
                className={`preset-pill ${active ? "active" : ""}`.trim()}
                aria-pressed={active}
                onClick={() => setSize(tile)}
              >
                <span className="preset-pill-label">{tile.item.label}</span>
                <span className="preset-pill-sub">{tile.item.sub} · {tile.width}×{tile.height}</span>
              </button>
            );
          })}
          {!m.activeVideoResolution && p.videoWidth > 0 && p.videoHeight > 0 ? (
            <span className="muted-text video-studio__length-note" data-testid="clip-size">{p.videoWidth} × {p.videoHeight}</span>
          ) : null}
        </div>

        <div className="preset-row" role="group" aria-label={t("videoStudio.tiles.length", { defaultValue: "Length" })}>
          <span className="preset-row-label">{t("videoStudio.tiles.length", { defaultValue: "Length" })}</span>
          {lengths.tiles.map((tile) => {
            const active = activeLength === tile;
            return (
              <button
                key={tile.seconds}
                type="button"
                className={`preset-pill ${active ? "active" : ""}`.trim()}
                aria-pressed={active}
                onClick={() => p.onVideoNumFramesChange(tile.frames)}
              >
                <span className="preset-pill-label">{t("videoStudio.tiles.seconds", { defaultValue: "{n} s", n: tile.seconds })}</span>
              </button>
            );
          })}
          <button
            type="button"
            className={`preset-pill ${activeLength ? "" : "active"}`.trim()}
            aria-pressed={!activeLength}
            title={t("videoStudio.tiles.customLengthTitle", { defaultValue: "Type the number of frames under More options." })}
            onClick={onCustomLength}
          >
            <span className="preset-pill-label">{t("preset.custom", { defaultValue: "Custom" })}</span>
          </button>
          {framesKnown ? (
            <span className="muted-text video-studio__length-note" aria-live="polite">
              {t("videoStudio.clipLength.line", {
                defaultValue: "Clip length: {seconds}s ({frames} frames ÷ {fps} fps)",
                seconds: (p.videoNumFrames / p.videoFps).toFixed(2).replace(/\.?0+$/, ""),
                frames: p.videoNumFrames,
                fps: p.videoFps,
              })}
            </span>
          ) : null}
        </div>

        {sizes.hidden || lengths.hidden ? (
          <p className="muted-text video-studio__fit-note" role="note" data-testid="video-fit-note">
            {sizes.hidden === "memory" && lengths.hidden
              ? t("videoStudio.tiles.needMoreMemory", {
                  defaultValue: "Larger sizes and longer clips need more memory than this computer has for this model.",
                })
              : sizes.hidden === "memory"
                ? t("videoStudio.tiles.sizesNeedMemory", { defaultValue: "Larger sizes need more memory than this computer has for this model." })
                : lengths.hidden
                  ? t("videoStudio.tiles.lengthsNeedMemory", { defaultValue: "Longer clips need more memory than this computer has for this model." })
                  : sizes.hidden === "model"
                    ? t("videoStudio.tiles.modelLimit", { defaultValue: "This model does not make larger sizes." })
                    : t("videoStudio.tiles.sizeCap", { defaultValue: "Sizes with a side over {max} px are not offered.", max: APP_MAX_SIDE })}
          </p>
        ) : null}
      </div>

      {variant?.maxPixels
        && Number.isFinite(p.videoWidth) && Number.isFinite(p.videoHeight)
        && p.videoWidth * p.videoHeight > variant.maxPixels ? (
        <p className="muted-text" role="note">
          {t("videoStudio.fields.maxPixelsNote", {
            defaultValue: "{name} renders at most {megapixels} megapixels per frame; this size is reduced to fit, keeping its shape.",
            name: variant.name,
            megapixels: (variant.maxPixels / 1_000_000).toFixed(1),
          })}
        </p>
      ) : null}

      {run.videoRiskShown !== "safe" ? (
        <div className={`callout image-callout ${generationSafety.riskLevel === "danger" && !generationSafety.onlyJust ? "error" : "warning"}`} role="alert">
          <p>
            {generationSafety.cannotRun ? null : <><strong>
              {generationSafety.onlyJust
                ? t("picturePages.onlyJustTitle", { defaultValue: "Only just enough memory" })
                : generationSafety.riskLevel === "danger"
                ? t("videoStudio.safety.dangerTitle", { defaultValue: "Likely to crash the backend" })
                : t("videoStudio.safety.warningTitle", { defaultValue: "Heads up — may struggle on this device" })}
              :
            </strong>{" "}</>}
            {generationSafety.reason}
          </p>
          {generationSafety.suggestion ? (
            <div className="button-row">
              <button
                className="secondary-button"
                type="button"
                onClick={run.handleApplySafeSettings}
                disabled={p.videoBusy}
                title={t("videoStudio.safety.applyTitle", { defaultValue: "Apply {label}", label: generationSafety.suggestion.label })}
              >
                {t("videoStudio.safety.useSafer", { defaultValue: "Use safer settings ({label})", label: generationSafety.suggestion.label })}
              </button>
            </div>
          ) : generationSafety.riskLevel === "danger" ? (
            <div className="button-row">
              <button
                className="secondary-button"
                type="button"
                onClick={() => p.onActiveTabChange(modelsPageRequest("video", "available"))}
                disabled={p.videoBusy}
              >
                {t("videoStudio.safety.browseSmaller", { defaultValue: "Browse smaller models" })}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
