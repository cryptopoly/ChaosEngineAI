/**
 * Which shapes and sizes Image Studio offers on its first row (D0174): the five common aspect ratios with the
 * rest behind "More", and only the megapixel sizes the selected model and this computer can run. A size that is
 * left off still works when typed by hand under More options, where the memory check answers it.
 */
import { IMAGE_ASPECTS, IMAGE_MEGAPIXELS, fitsLimit, sizeForPixels, type Aspect, type SizeLimit } from "../../utils/sizePresets";

/** The shapes people ask for most; the others sit behind "More". */
export const COMMON_ASPECT_IDS: readonly string[] = ["1:1", "3:2", "2:3", "16:9", "9:16"];

export function splitAspects(): { common: Aspect[]; more: Aspect[] } {
  return {
    common: IMAGE_ASPECTS.filter((aspect) => COMMON_ASPECT_IDS.includes(aspect.id)),
    more: IMAGE_ASPECTS.filter((aspect) => !COMMON_ASPECT_IDS.includes(aspect.id)),
  };
}

export type SizeOfferState = "offered" | "needsMemory" | "overLimit" | "underLimit";

export interface SizeOffer {
  id: string;
  label: string;
  width: number;
  height: number;
  state: SizeOfferState;
}

/**
 * Every megapixel preset at this aspect, with whether it can run: inside the model's own limits first, then
 * inside this computer's memory (`tooBigForMemory` is the Studio's danger-level memory check).
 */
export function offerSizes(
  aspect: Aspect,
  limit: SizeLimit,
  tooBigForMemory: (size: { width: number; height: number }) => boolean,
): SizeOffer[] {
  return IMAGE_MEGAPIXELS.map((option) => {
    const size = sizeForPixels(aspect, option.mp * 1_000_000);
    let state: SizeOfferState = "offered";
    if (!fitsLimit(size, limit)) {
      state = limit.minSide && Math.min(size.width, size.height) < limit.minSide ? "underLimit" : "overLimit";
    } else if (tooBigForMemory(size)) {
      state = "needsMemory";
    }
    return { id: option.id, label: option.label, ...size, state };
  });
}

/** True when the size is exactly one of the presets (an aspect at a megapixel step), so nothing was typed by hand. */
export function isPresetSize(width: number, height: number): boolean {
  return IMAGE_ASPECTS.some((aspect) =>
    IMAGE_MEGAPIXELS.some((option) => {
      const size = sizeForPixels(aspect, option.mp * 1_000_000);
      return size.width === width && size.height === height;
    }),
  );
}
