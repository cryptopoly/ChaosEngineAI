/**
 * The Upscale tab's size row: 2x, 4x and the target heights this video and the chosen upscaler can make. A size that
 * cannot be made gets no tile (UX declutter phase 4); one note per reason says why (the side limit, a size not read
 * yet, a target no taller than the video, the quality tier's 4K cap or this card's memory).
 */
import { useTranslation } from "react-i18next";
import type { VideoUpscaleQualityModel } from "../../api/videoUpscale";
import { MAX_SIDE, SIZE_CHOICES, qualityNeedGb, qualitySizeBlock, sizeOption, type SizeChoice, type VideoSize } from "./upscaleLogic";

export interface UpscaleSizeRowProps {
  sizeChoice: SizeChoice;
  onSize: (choice: SizeChoice) => void;
  sourceSize: VideoSize | null;
  /** The quality row when the quality tier is chosen (its own size limits apply), else null. */
  quality: VideoUpscaleQualityModel | null;
  /** A video is chosen: before that, the note that target sizes wait for its size is noise. */
  hasSource?: boolean;
}

/** Whether a size can be picked with this source and upscaler. */
export function sizeOffered(choice: SizeChoice, sourceSize: VideoSize | null, quality: VideoUpscaleQualityModel | null): boolean {
  const option = sizeOption(choice, sourceSize);
  return option.block === null && (quality ? qualitySizeBlock(option.size, quality) === null : true);
}

export function UpscaleSizeRow({ sizeChoice, onSize, sourceSize, quality, hasSource = true }: UpscaleSizeRowProps) {
  const { t } = useTranslation("studio");
  const label = t("videoUpscale.size.label", { defaultValue: "Size" });

  const blockText = (choice: SizeChoice): string | null => {
    const option = sizeOption(choice, sourceSize);
    if (option.block === "limit" && option.size) {
      return t("videoUpscale.size.limit", {
        defaultValue: "The result would be {width}x{height}; the limit is {max} pixels on a side. Choose a smaller scale or a smaller target size.",
        width: option.size.width, height: option.size.height, max: MAX_SIDE,
      });
    }
    if (option.block === "needsSize") {
      if (!hasSource) return null;
      return t("videoUpscale.size.needsSize", {
        defaultValue: "Sizes such as 1080p show once the video's own size has been read.",
      });
    }
    if (option.block === "notBigger") {
      return t("videoUpscale.size.notBigger", { defaultValue: "The video is already this tall or taller." });
    }
    const quick = quality ? qualitySizeBlock(option.size, quality) : null;
    if (quick === "qualityTooBig" && quality) {
      return t("videoUpscale.qualityTier.sizeTooBig", {
        defaultValue: "The quality upscaler makes at most {width} × {height}; 4K is not offered. Choose a smaller size or the fast upscaler.",
        width: quality.maxOutputWidth, height: quality.maxOutputHeight,
      });
    }
    if (quick === "qualityNeedsMore" && quality && option.size) {
      return t("videoUpscale.qualityTier.sizeNeedsMore", {
        defaultValue: "{width} × {height} needs a graphics card with {need} GB for the quality upscaler.",
        width: option.size.width, height: option.size.height, need: qualityNeedGb(option.size, quality) ?? 0,
      });
    }
    return null;
  };

  const offered = SIZE_CHOICES.filter((choice) => sizeOffered(choice, sourceSize, quality));
  const notes = Array.from(new Set(SIZE_CHOICES.map(blockText).filter((note): note is string => Boolean(note))));
  const chosen = offered.includes(sizeChoice) ? sizeOption(sizeChoice, sourceSize).size : null;
  const sizeLabel = (choice: SizeChoice) =>
    choice === "2x"
      ? t("videoUpscale.size.x2", { defaultValue: "2x" })
      : choice === "4x"
        ? t("videoUpscale.size.x4", { defaultValue: "4x" })
        : t("videoUpscale.size.target", { defaultValue: "{height}p", height: choice.replace("p", "") });

  return (
    <div className="control-stack">
      <span className="eyebrow">{label}</span>
      {offered.length > 0 ? (
        <div className="image-pill-row" role="radiogroup" aria-label={label}>
          {offered.map((choice) => {
            const size = sizeOption(choice, sourceSize).size;
            return (
              <button
                key={choice}
                type="button"
                role="radio"
                aria-checked={sizeChoice === choice}
                className={`pill-button${sizeChoice === choice ? " active" : ""}`}
                onClick={() => onSize(choice)}
              >
                <strong>{sizeLabel(choice)}</strong>
                {size ? <span>{size.width} × {size.height}</span> : null}
              </button>
            );
          })}
        </div>
      ) : null}
      {chosen ? (
        <p className="muted-text">
          {t("videoUpscale.size.result", { defaultValue: "The result will be {width} × {height}.", width: chosen.width, height: chosen.height })}
        </p>
      ) : null}
      {notes.map((note) => <p key={note} className="muted-text">{note}</p>)}
    </div>
  );
}
