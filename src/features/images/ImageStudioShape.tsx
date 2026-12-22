/**
 * Image Studio's first-row choices: shape (six common aspect ratios, the rest behind "More"), size (only the
 * megapixel steps the model and this computer can run, D0174) and the quality preset (the model's own step count,
 * fewer or more) with the Preview switch.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { ImageQualityPreset } from "../../types";
import { IMAGE_ASPECTS, fitsLimit, nearestAspect, nearestMegapixels, sizeForPixels, type Aspect, type SizeLimit } from "../../utils/sizePresets";
import { shapeUse } from "../../utils/shapeUse";
import { offeredStepPresets, type StepPresets } from "../../utils/stepPresets";
import { splitAspects, splitSizeOffers, type SizeOffer } from "./imageStudioSizes";

export interface ImageStudioShapeProps {
  imageWidth: number;
  imageHeight: number;
  onSizeChange: (width: number, height: number) => void;
  sizeLimit: SizeLimit;
  /** Every megapixel step at the current shape, with whether it can run (`offerSizes`). */
  sizeOffers: SizeOffer[];
  /** Why a shape button is off at the current size. */
  sizeOffReason: (size: { width: number; height: number }) => string;
  /** The model's step count per quality preset, and the count that runs now. */
  stepPresets: StepPresets;
  runSteps: number;
  onApplyImageQuality: (presetId: ImageQualityPreset) => void;
  qualityLabelFor: (id: string) => string;
  qualityHintFor: (id: string) => string;
  imageDraftMode: boolean;
  onImageDraftModeChange: (value: boolean) => void;
}

export function ImageStudioShape({
  imageWidth,
  imageHeight,
  onSizeChange,
  sizeLimit,
  sizeOffers,
  sizeOffReason,
  stepPresets,
  runSteps,
  onApplyImageQuality,
  qualityLabelFor,
  qualityHintFor,
  imageDraftMode,
  onImageDraftModeChange,
}: ImageStudioShapeProps) {
  const { t } = useTranslation("studio");
  const [moreOpen, setMoreOpen] = useState(false);
  const stepsText = (count: number): string =>
    t("image.modal.stepsCount", { defaultValue: "{count, plural, one {# step} other {# steps}}", count });
  const { common, more } = splitAspects();
  const activeAspect = nearestAspect(imageWidth, imageHeight, IMAGE_ASPECTS);
  const activeMegapixels = nearestMegapixels(imageWidth, imageHeight);
  const currentPixels = (activeMegapixels?.mp ?? (imageWidth * imageHeight) / 1_000_000) * 1_000_000;
  // A rare shape that is in use is shown without opening "More" first.
  const showMore = moreOpen || more.some((aspect) => aspect.id === activeAspect?.id);

  const aspectButton = (aspect: Aspect) => {
    const size = sizeForPixels(aspect, currentPixels);
    const ok = fitsLimit(size, sizeLimit);
    return (
      <button
        key={aspect.id}
        className={activeAspect?.id === aspect.id ? "segment active" : "segment"}
        type="button"
        disabled={!ok}
        aria-pressed={activeAspect?.id === aspect.id}
        title={ok ? [shapeUse(t, aspect.id), `${size.width} x ${size.height}`].filter(Boolean).join(" · ") : sizeOffReason(size)}
        onClick={() => onSizeChange(size.width, size.height)}
      >
        {aspect.label}
      </button>
    );
  };

  // First row: the sizes that can run (all of them when none can). The size in use reads as "Current size".
  const split = splitSizeOffers(sizeOffers, { width: imageWidth, height: imageHeight });
  const shownSizes = split.firstRow;
  const leftOutNote = split.note === "needMemory"
    ? t("imageStudio.sizes.needMemory", {
        defaultValue: "Larger sizes need more memory than this computer has. They are under More options.",
      })
    : split.note === "overLimit"
      ? t("imageStudio.sizes.overLimit", { defaultValue: "Larger sizes are above this model's size limit." })
      : null;

  return (
    <div className="image-studio__shape">
      <div className="control-stack">
        <span className="eyebrow">{t("sizePresets.aspect")}</span>
        <div className="image-studio__segments" role="group" aria-label={t("sizePresets.aspect")}>
          {common.map(aspectButton)}
          {showMore ? more.map(aspectButton) : null}
          {more.some((aspect) => aspect.id === activeAspect?.id) ? null : (
            <button className="segment image-studio__more" type="button" aria-expanded={moreOpen} onClick={() => setMoreOpen(!moreOpen)}>
              {moreOpen
                ? t("imageStudio.sizes.fewerShapes", { defaultValue: "Fewer" })
                : t("imageStudio.sizes.moreShapes", { defaultValue: "More" })}
            </button>
          )}
        </div>
      </div>

      <div className="control-stack">
        <span className="eyebrow">{t("sizePresets.size")}</span>
        <div className="image-studio__segments" role="group" aria-label={t("sizePresets.size")}>
          {shownSizes.map((offer) => (
            <button
              key={offer.id}
              className={split.activeId === offer.id ? "segment active" : "segment"}
              type="button"
              data-size={offer.id}
              aria-pressed={split.activeId === offer.id}
              title={`${offer.width} x ${offer.height}`}
              onClick={() => onSizeChange(offer.width, offer.height)}
            >
              {offer.label}
            </button>
          ))}
          <span className="muted-text image-studio__size-now">
            {t("sizePresets.current", {
              width: imageWidth,
              height: imageHeight,
              megapixels: ((imageWidth * imageHeight) / 1_000_000).toFixed(1),
            })}
          </span>
        </div>
        {leftOutNote ? <p className="muted-text image-studio__note" data-note="sizes-left-out">{leftOutNote}</p> : null}
        {imageDraftMode ? (
          <p className="muted-text image-studio__note" role="note">
            {t("imageStudio.draft.sizeKept", {
              defaultValue: "Preview is on: this run renders at 512 px on the long edge. Your size is kept for when you turn Preview off.",
            })}
          </p>
        ) : null}
      </div>

      <div className="control-stack">
        <span className="eyebrow">{t("image.qualityPreset", { defaultValue: "Quality preset" })}</span>
        <div className="image-studio__segments" role="group" aria-label={t("image.qualityPreset", { defaultValue: "Quality preset" })}>
          <button
            className={imageDraftMode ? "segment active" : "segment"}
            type="button"
            aria-pressed={imageDraftMode}
            onClick={() => onImageDraftModeChange(!imageDraftMode)}
            title={t("imageStudio.draft.tooltip", {
              defaultValue:
                "Force a 512px long-edge render for fast prompt iteration. Output saves at the draft size — disable for a full-resolution final pass.",
            })}
          >
            {t("image.previewLabel", { defaultValue: "Preview" })}
          </button>
          {offeredStepPresets(stepPresets).map((preset) => (
            <button
              key={preset.id}
              className={runSteps === preset.steps ? "segment active" : "segment"}
              type="button"
              aria-pressed={runSteps === preset.steps}
              title={`${qualityHintFor(preset.id)} · ${stepsText(preset.steps)}`}
              onClick={() => onApplyImageQuality(preset.id)}
            >
              {qualityLabelFor(preset.id)}
            </button>
          ))}
          <span className="muted-text image-studio__steps-now" data-testid="image-run-steps">{stepsText(runSteps)}</span>
        </div>
      </div>
    </div>
  );
}
