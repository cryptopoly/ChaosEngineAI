/**
 * Which shape, size and length tiles the Video Studio offers (D0174): only those the chosen model
 * allows and this computer has the memory for. A tile that would end in a refusal is left out, and
 * the Studio says once why the list stops where it does. The exact fields under More options still
 * take any value the model allows; the backend refuses a run that does not fit.
 */
import { clampNumFrames, type FrameGrid } from "../../hooks/videoStateDefaults";
import { VIDEO_ASPECTS, VIDEO_RESOLUTIONS, fitsLimit, nearestAspect, sizeForShortEdge, type Aspect, type SizeLimit } from "../../utils/sizePresets";

export type SizeRisk = "safe" | "caution" | "danger";

/** Why tiles were left out: this computer's memory, the model's own size limit, or the app's largest side. */
export type HiddenReason = "memory" | "model" | "cap" | null;

/** The longest side the app takes when a model names no limit of its own (`fitsLimit`). */
export const APP_MAX_SIDE = 4096;

export interface SizeTile<T> {
  item: T;
  width: number;
  height: number;
}

export interface Offered<T> {
  tiles: SizeTile<T>[];
  hidden: HiddenReason;
}

type Resolution = (typeof VIDEO_RESOLUTIONS)[number];

/**
 * Resolution tiles for an aspect. Kept: every size inside the model's limit that is not at danger
 * level, the smallest allowed size when none passes (so there is always one to pick), and the size
 * in use (so the page never hides the current value).
 */
export function offeredResolutions(opts: {
  aspect: Aspect;
  limit: SizeLimit;
  riskFor: (size: { width: number; height: number }) => SizeRisk;
  activeId?: string | null;
}): Offered<Resolution> {
  const all = VIDEO_RESOLUTIONS.map((item) => ({ item, ...sizeForShortEdge(opts.aspect, item.shortEdge) }));
  const allowed = all.filter((tile) => fitsLimit(tile, opts.limit));
  const keep = new Set(allowed.filter((tile) => opts.riskFor(tile) !== "danger").map((tile) => tile.item.id));
  if (keep.size === 0 && allowed.length > 0) keep.add(allowed[0].item.id);
  const memoryHidden = allowed.some((tile) => !keep.has(tile.item.id));
  // Past the app's own cap and not the model's: the model names no longest side and nothing else of it excludes the size.
  const overCapOnly = (tile: { width: number; height: number }) =>
    !(opts.limit.maxSide && opts.limit.maxSide > 0)
    && Math.max(tile.width, tile.height) > APP_MAX_SIDE
    && fitsLimit(tile, { ...opts.limit, maxSide: Number.MAX_SAFE_INTEGER });
  const excluded = all.filter((tile) => !fitsLimit(tile, opts.limit));
  const modelHidden = excluded.some((tile) => !overCapOnly(tile));
  const capHidden = excluded.length > 0 && !modelHidden;
  if (opts.activeId) keep.add(opts.activeId);
  return {
    tiles: all.filter((tile) => keep.has(tile.item.id)),
    hidden: memoryHidden ? "memory" : modelHidden ? "model" : capHidden ? "cap" : null,
  };
}

/** Aspect tiles whose size at this short edge is inside the model's limit, plus the one in use. */
export function offeredAspects(opts: { shortEdge: number; limit: SizeLimit; activeId?: string | null }): SizeTile<Aspect>[] {
  return VIDEO_ASPECTS.map((item) => ({ item, ...sizeForShortEdge(item, opts.shortEdge) })).filter(
    (tile) => tile.item.id === opts.activeId || fitsLimit(tile, opts.limit),
  );
}

/** How far a picture's shape may be off the clip's (log of the ratio) before the page speaks of it: a tenth. */
const CLEARLY_OTHER_SHAPE = 0.1;

type Sides = { width: number; height: number };

const shapeGap = (one: Sides, other: Sides) => Math.abs(Math.log(one.width / one.height / (other.width / other.height)));

/** A start picture whose shape is clearly not the clip's, so that parts of it can be cut off. */
export function isOtherShape(picture: Sides, clip: Sides): boolean {
  // Under 256 a side is still being typed: no model makes a clip that small.
  return Math.min(clip.width, clip.height) >= 256 && shapeGap(picture, clip) > CLEARLY_OTHER_SHAPE;
}

/**
 * The clip size in a start picture's shape at the same short edge, or a smaller one where the model allows no more.
 * Null when no size the model makes comes closer than the clip's own.
 */
export function sizeForPicture(
  picture: Sides,
  clip: Sides,
  shortEdge: number,
  limit: SizeLimit,
): Sides | null {
  const aspect = nearestAspect(picture.width, picture.height, VIDEO_ASPECTS)
    ?? { id: "picture", label: "", w: picture.width, h: picture.height };
  for (let edge = shortEdge; edge >= Math.max(256, limit.minSide ?? 0); edge -= 64) {
    const size = sizeForShortEdge(aspect, edge);
    if (fitsLimit(size, limit)) return shapeGap(size, picture) < shapeGap(clip, picture) ? size : null;
  }
  return null;
}

/** Most frames the Studio's Frames field takes. */
export const MAX_STUDIO_FRAMES = 257;

/** A side the model takes: inside its limits, on a multiple of its own step (`sizeStep` of its row). */
export function snapSide(value: number, limit: SizeLimit, step: number, fallback: number): number {
  const max = Math.floor((limit.maxSide && limit.maxSide > 0 ? limit.maxSide : APP_MAX_SIDE) / step) * step;
  const min = Math.min(max, Math.ceil(Math.max(256, limit.minSide ?? 0) / step) * step);
  const wanted = Number.isFinite(value) && value > 0 ? value : fallback;
  return Math.max(min, Math.min(max, Math.round(wanted / step) * step));
}

/** Frames for a clip of `seconds`: 8k + 1, which every video family here accepts (Wan wants 4k + 1, LTX 8k + 1). */
export function framesForSeconds(seconds: number, fps: number): number {
  return Math.max(1, Math.round((seconds * fps) / 8)) * 8 + 1;
}

export interface LengthTile {
  seconds: number;
  frames: number;
}

/** Common clip lengths plus the model's own default, shortest first. */
export function lengthChoices(defaultSeconds: number | null | undefined): number[] {
  const choices = new Set([2, 4, 6, 8]);
  if (defaultSeconds && defaultSeconds > 0) choices.add(Math.round(defaultSeconds));
  return [...choices].sort((a, b) => a - b);
}

/** Length tiles this computer can run at the current size; the shortest stays when none passes. */
export function offeredLengths(opts: {
  fps: number;
  choices: readonly number[];
  riskFor: (frames: number) => SizeRisk;
  /** The frame counts the model takes, where 8k + 1 is not one of them (MiniMax H3). */
  grid?: FrameGrid | null;
}): { tiles: LengthTile[]; hidden: boolean } {
  if (!Number.isFinite(opts.fps) || opts.fps <= 0) return { tiles: [], hidden: false };
  const all = opts.choices
    .map((seconds) => ({ seconds, frames: framesForSeconds(seconds, opts.fps) }))
    .filter((tile) => tile.frames <= MAX_STUDIO_FRAMES)
    .map((tile) => ({ ...tile, frames: clampNumFrames(tile.frames, opts.grid) }));
  const runnable = all.filter((tile) => opts.riskFor(tile.frames) !== "danger");
  const tiles = runnable.length > 0 ? runnable : all.slice(0, 1);
  return { tiles, hidden: tiles.length < all.length };
}
