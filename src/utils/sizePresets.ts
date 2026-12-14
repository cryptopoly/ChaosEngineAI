/**
 * Standard size terms for the Studios: aspect ratios and megapixels for images, named resolutions
 * (HD, Full HD, 4K ...) for video. Each button resolves to a width and height; a button that would
 * go past the model's own limits is reported as unavailable so the Studio can grey it out.
 */

export interface Aspect {
  id: string;
  label: string;
  w: number;
  h: number;
  /** Grid the sizes of this shape snap to (default 64). */
  step?: number;
}

export interface SizeLimit {
  maxSide?: number | null;
  maxPixels?: number | null;
  minSide?: number | null;
}

export const IMAGE_ASPECTS: Aspect[] = [
  { id: "1:1", label: "1:1", w: 1, h: 1 },
  { id: "3:2", label: "3:2", w: 3, h: 2 },
  { id: "2:3", label: "2:3", w: 2, h: 3 },
  // On a grid of 64 this shape gives the same 0.5 MP size as 3:4 (640 x 832). Image sizes are valid on multiples
  // of 16 for every model, and there 4:5 is exact: 640 x 800, 896 x 1120.
  { id: "4:5", label: "4:5", w: 4, h: 5, step: 16 },
  { id: "4:3", label: "4:3", w: 4, h: 3 },
  { id: "3:4", label: "3:4", w: 3, h: 4 },
  { id: "16:9", label: "16:9", w: 16, h: 9 },
  { id: "9:16", label: "9:16", w: 9, h: 16 },
  { id: "21:9", label: "21:9", w: 21, h: 9 },
];

export const IMAGE_MEGAPIXELS: Array<{ id: string; label: string; mp: number }> = [
  { id: "0.5", label: "0.5 MP", mp: 0.5 },
  { id: "1", label: "1 MP", mp: 1 },
  { id: "2", label: "2 MP", mp: 2 },
  { id: "4", label: "4 MP", mp: 4 },
  { id: "8", label: "8 MP", mp: 8 },
];

/** Video resolutions by the short edge, named the way people ask for them. */
export const VIDEO_RESOLUTIONS: Array<{ id: string; label: string; sub: string; shortEdge: number }> = [
  { id: "sd", label: "SD", sub: "480p", shortEdge: 480 },
  { id: "hd", label: "HD", sub: "720p", shortEdge: 720 },
  { id: "fhd", label: "Full HD", sub: "1080p", shortEdge: 1080 },
  { id: "qhd", label: "2K", sub: "1440p", shortEdge: 1440 },
  { id: "uhd", label: "4K", sub: "2160p", shortEdge: 2160 },
  { id: "8k", label: "8K", sub: "4320p", shortEdge: 4320 },
];

export const VIDEO_ASPECTS: Aspect[] = [
  { id: "16:9", label: "16:9", w: 16, h: 9 },
  { id: "9:16", label: "9:16", w: 9, h: 16 },
  { id: "1:1", label: "1:1", w: 1, h: 1 },
  { id: "4:5", label: "4:5", w: 4, h: 5 },
  { id: "3:4", label: "3:4", w: 3, h: 4 },
  { id: "4:3", label: "4:3", w: 4, h: 3 },
  { id: "21:9", label: "21:9", w: 21, h: 9 },
];

const STEP = 64;

function snap(value: number, step = STEP): number {
  return Math.max(step, Math.round(value / step) * step);
}

/** Image sizes are valid on multiples of 16 for every model. */
const FINE_STEP = 16;
/** How far a size may be off a shape (log of the ratio) and still read back as it: `nearestAspect`'s limit. */
const SHAPE_TOLERANCE = 0.04;

function onGrid(ratio: number, pixels: number, step: number): { width: number; height: number } {
  const width = snap(Math.sqrt(pixels * ratio), step);
  return { width, height: snap(width / ratio, step) };
}

/**
 * Width and height for an aspect at a pixel count, snapped to multiples of 64 (or the aspect's own step). Where that
 * grid bends a small size out of its shape (16:9 at 0.5 MP is 960 x 512, 5.5 % too wide), the grid of 16 is used.
 */
export function sizeForPixels(aspect: Aspect, pixels: number): { width: number; height: number } {
  const ratio = aspect.w / aspect.h;
  const size = onGrid(ratio, pixels, aspect.step ?? STEP);
  if (Math.abs(Math.log(size.width / size.height / ratio)) <= SHAPE_TOLERANCE) return size;
  return onGrid(ratio, pixels, FINE_STEP);
}

/** Width and height for an aspect when the short edge is ``shortEdge`` pixels. */
export function sizeForShortEdge(aspect: Aspect, shortEdge: number): { width: number; height: number } {
  const portraitOrSquare = aspect.h >= aspect.w;
  const ratio = aspect.w / aspect.h;
  if (portraitOrSquare) {
    const width = snap(shortEdge);
    return { width, height: snap(width / ratio) };
  }
  const height = snap(shortEdge);
  return { width: snap(height * ratio), height };
}

export function fitsLimit(size: { width: number; height: number }, limit: SizeLimit): boolean {
  const maxSide = limit.maxSide && limit.maxSide > 0 ? limit.maxSide : 4096;
  if (Math.max(size.width, size.height) > maxSide) return false;
  if (limit.maxPixels && limit.maxPixels > 0 && size.width * size.height > limit.maxPixels) return false;
  if (limit.minSide && Math.min(size.width, size.height) < limit.minSide) return false;
  return true;
}

/** The aspect closest to a width and height (by ratio), or null when none is within 4 %. */
export function nearestAspect(width: number, height: number, aspects: Aspect[]): Aspect | null {
  if (!width || !height) return null;
  const ratio = width / height;
  let best: Aspect | null = null;
  let bestGap = Infinity;
  for (const aspect of aspects) {
    const gap = Math.abs(Math.log(ratio / (aspect.w / aspect.h)));
    if (gap < bestGap) {
      best = aspect;
      bestGap = gap;
    }
  }
  return bestGap <= SHAPE_TOLERANCE ? best : null;
}

/** The megapixel option closest to the current size (within 25 %), or null. */
export function nearestMegapixels(width: number, height: number): (typeof IMAGE_MEGAPIXELS)[number] | null {
  const mp = (width * height) / 1_000_000;
  let best: (typeof IMAGE_MEGAPIXELS)[number] | null = null;
  let bestGap = Infinity;
  for (const option of IMAGE_MEGAPIXELS) {
    const gap = Math.abs(Math.log(mp / option.mp));
    if (gap < bestGap) {
      best = option;
      bestGap = gap;
    }
  }
  return bestGap <= 0.25 ? best : null;
}

/** The video resolution whose short edge matches the current size, or null. */
export function nearestVideoResolution(width: number, height: number): (typeof VIDEO_RESOLUTIONS)[number] | null {
  const shortEdge = Math.min(width, height);
  return VIDEO_RESOLUTIONS.find((item) => Math.abs(item.shortEdge - shortEdge) <= 32) ?? null;
}
