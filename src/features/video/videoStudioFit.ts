/**
 * Which shape, size and length tiles the Video Studio offers (D0174): only those the chosen model
 * allows and this computer has the memory for. A tile that would end in a refusal is left out, and
 * the Studio says once why the list stops where it does. The exact fields under More options still
 * take any value the model allows; the backend refuses a run that does not fit.
 */
import { VIDEO_ASPECTS, VIDEO_RESOLUTIONS, fitsLimit, sizeForShortEdge, type Aspect, type SizeLimit } from "../../utils/sizePresets";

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

/** Most frames the Studio's Frames field takes. */
export const MAX_STUDIO_FRAMES = 257;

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
}): { tiles: LengthTile[]; hidden: boolean } {
  if (!Number.isFinite(opts.fps) || opts.fps <= 0) return { tiles: [], hidden: false };
  const all = opts.choices
    .map((seconds) => ({ seconds, frames: framesForSeconds(seconds, opts.fps) }))
    .filter((tile) => tile.frames <= MAX_STUDIO_FRAMES);
  const runnable = all.filter((tile) => opts.riskFor(tile.frames) !== "danger");
  const tiles = runnable.length > 0 ? runnable : all.slice(0, 1);
  return { tiles, hidden: tiles.length < all.length };
}
