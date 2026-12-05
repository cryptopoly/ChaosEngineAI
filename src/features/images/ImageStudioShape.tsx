/**
 * Image Studio's first-row choices: shape (five common aspect ratios, the rest behind "More"), size (only the
 * megapixel steps the model and this computer can run, D0174) and the quality tier with the Preview switch.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { IMAGE_QUALITY_PRESETS } from "../../constants";
import type { ImageQualityPreset } from "../../types";
import { IMAGE_ASPECTS, fitsLimit, nearestAspect, nearestMegapixels, sizeForPixels, type Aspect, type SizeLimit } from "../../utils/sizePresets";
import { splitAspects, type SizeOffer } from "./imageStudioSizes";

export interface ImageStudioShapeProps {
  imageWidth: number;
  imageHeight: number;
  onSizeChange: (width: number, height: number) => void;
  sizeLimit: SizeLimit;
  /** Every megapixel step at the current shape, with whether it can run (`offerSizes`). */
  sizeOffers: SizeOffer[];
  /** Why a shape button is off at the current size. */
  sizeOffReason: (size: { width: number; height: number }) => string;
  qualityId: ImageQualityPreset;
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
  qualityId,
  onApplyImageQuality,
  qualityLabelFor,
  qualityHintFor,
  imageDraftMode,
  onImageDraftModeChange,
}: ImageStudioShapeProps) {
  const { t } = useTranslation("studio");
  const [moreOpen, setMoreOpen] = useState(false);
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
        title={ok ? `${size.width} x ${size.height}` : sizeOffReason(size)}
        onClick={() => onSizeChange(size.width, size.height)}
      >
        {aspect.label}
      </button>
    );
  };

  // First row: what can run, plus the size in use whatever its state, so the row always shows where you are.
  const shownSizes = sizeOffers.filter((offer) => offer.state === "offered" || offer.id === activeMegapixels?.id);
  const leftOut = sizeOffers.filter((offer) => !shownSizes.includes(offer));
  const leftOutNote = leftOut.some((offer) => offer.state === "needsMemory")
    ? t("imageStudio.sizes.needMemory", {
        defaultValue: "Larger sizes need more memory than this computer has. They are under More options.",
      })
    : leftOut.some((offer) => offer.state === "overLimit")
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
              className={activeMegapixels?.id === offer.id ? "segment active" : "segment"}
              type="button"
              data-size={offer.id}
              aria-pressed={activeMegapixels?.id === offer.id}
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
        <span className="eyebrow">{t("image.qualityPreset", { defaultValue: "Quality Preset" })}</span>
        <div className="image-studio__segments" role="group" aria-label={t("image.qualityPreset", { defaultValue: "Quality Preset" })}>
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
          {IMAGE_QUALITY_PRESETS.map((preset) => (
            <button
              key={preset.id}
              className={qualityId === preset.id ? "segment active" : "segment"}
              type="button"
              aria-pressed={qualityId === preset.id}
              title={qualityHintFor(preset.id)}
              onClick={() => onApplyImageQuality(preset.id)}
            >
              {qualityLabelFor(preset.id)}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
