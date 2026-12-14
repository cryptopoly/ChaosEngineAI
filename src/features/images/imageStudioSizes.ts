/**
 * Which shapes and sizes Image Studio offers on its first row (D0174): the six common aspect ratios with the
 * rest behind "More", and only the megapixel sizes the selected model and this computer can run. A size that is
 * left off still works when typed by hand under More options, where the memory check answers it.
 */
import { IMAGE_ASPECTS, IMAGE_MEGAPIXELS, fitsLimit, sizeForPixels, type Aspect, type SizeLimit } from "../../utils/sizePresets";

/** The shapes people ask for most; the others sit behind "More". */
export const COMMON_ASPECT_IDS: readonly string[] = ["1:1", "3:2", "2:3", "4:5", "16:9", "9:16"];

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

export interface SizeSplit {
  /** The size buttons of the first row. */
  firstRow: SizeOffer[];
  /** Sizes above everything that can run here, for the "Larger sizes" row under More options. */
  larger: SizeOffer[];
  /** Why sizes are missing from the first row, when some are. */
  note: "needMemory" | "overLimit" | null;
  /** The preset the current size is exactly, if any. A size typed by hand matches none. */
  activeId: string | null;
}

/**
 * Splits the megapixel steps between the first row and "Larger sizes" (D0174). A step moves to "Larger sizes"
 * only when it needs more memory than this computer has and is bigger than a step that does run, so a smaller
 * size is never called larger. When no step runs at all (the model alone is over the memory), every step the
 * model allows stays on the first row and the danger callout does the talking. The current size is marked on
 * whichever row holds it and is never added as a button of its own.
 */
export function splitSizeOffers(offers: SizeOffer[], current: { width: number; height: number }): SizeSplit {
  const pixels = (offer: SizeOffer) => offer.width * offer.height;
  const allowed = offers.filter((offer) => offer.state === "offered" || offer.state === "needsMemory");
  const largestRunnable = Math.max(0, ...allowed.filter((offer) => offer.state === "offered").map(pixels));
  const larger = largestRunnable > 0
    ? allowed.filter((offer) => offer.state === "needsMemory" && pixels(offer) > largestRunnable)
    : [];
  const firstRow = allowed.filter((offer) => !larger.includes(offer));
  const note = larger.length > 0 ? "needMemory" : offers.some((offer) => offer.state === "overLimit") ? "overLimit" : null;
  const active = offers.find((offer) => offer.width === current.width && offer.height === current.height);
  return { firstRow, larger, note, activeId: active?.id ?? null };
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
