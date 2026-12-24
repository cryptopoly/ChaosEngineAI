/**
 * Defaults + per-family overrides for the video Studio.
 *
 * Lives outside ``useVideoState`` so the constants don't fall back into
 * the hook closure on every re-render. Values are conservative on
 * purpose — the first out-of-box generate must complete on Apple Silicon
 * unified memory rather than detonating Metal with a giant attention
 * tensor (regression: Wan 2.1 1.3B at 832×480 × 96 frames × 50 steps
 * blew up MPS during initial testing).
 */

export const MAX_VIDEO_SEED = 2147483647;
/** Hard ceiling on a video edge; each model's own maxSide (catalog) is lower and applied by the Studio. */
export const MAX_VIDEO_SIDE = 8192;

export const DEFAULT_VIDEO_NUM_FRAMES = 33;
export const DEFAULT_VIDEO_FPS = 24;
export const DEFAULT_VIDEO_STEPS = 30;
export const DEFAULT_VIDEO_GUIDANCE = 5.0;


// Baseline negative prompt that's generic enough to apply across every
// open-source video model we ship (LTX, Wan, HunyuanVideo, Mochi). With
// the field blank the models render without any corrective signal and
// produce noticeably worse geometry/anatomy — especially on LTX, which
// has the weakest priors. Users can edit or clear this if they have a
// model-specific preference.
export const DEFAULT_VIDEO_NEGATIVE_PROMPT =
  "worst quality, low quality, blurry, distorted, deformed, bad anatomy, "
  + "watermark, text, logo, static, frozen frame, jittery, flickering";


// Per-family recommended CFG. LTX dev pipelines commonly use CFG 3.0;
// the distilled LTX-2 MLX path ignores CFG entirely, but keeping the
// visible slider at 3.0 avoids over-guiding when the user switches to
// dev. HunyuanVideo benefits from stronger guidance. Everything else
// stays on the generic default.
export function recommendedGuidanceForRepo(repo: string | null | undefined): number {
  if (!repo) return DEFAULT_VIDEO_GUIDANCE;
  const lowered = repo.toLowerCase();
  if (lowered.includes("ltx")) return 3.0;
  if (lowered.includes("hunyuan")) return 6.0;
  return DEFAULT_VIDEO_GUIDANCE;
}


/** What the negative prompt starts as: a distilled row runs without guidance, so none is written for it. */
export function defaultNegativePrompt(variant: { fixedSteps?: boolean; fixedSampler?: boolean } | null | undefined): string {
  return variant?.fixedSteps || variant?.fixedSampler ? "" : DEFAULT_VIDEO_NEGATIVE_PROMPT;
}

/** The frame counts a model takes, ``frameStep`` x k + ``frameOffset`` (its catalogue row). */
export interface FrameGrid {
  frameStep?: number;
  frameOffset?: number;
}

/** The nearest frame count the model takes, up to 257, so the number in the field is the clip that is made. Without a
 * rule it is Wan's 4k + 1. */
export function clampNumFrames(value: number, grid?: FrameGrid | null): number {
  const step = grid?.frameStep ?? 4;
  const offset = grid?.frameOffset ?? 1;
  // As the backend: the shortest clip is one step past a single frame; MiniMax H3's 17k + 5 starts at 5.
  const least = offset > 1 ? offset : offset + step;
  const wanted = Math.max(least, Math.min(257, Number.isFinite(value) ? value : DEFAULT_VIDEO_NUM_FRAMES));
  return Math.min(offset + Math.round((wanted - offset) / step) * step, offset + Math.floor((257 - offset) / step) * step);
}


/** FU-475: the frame count the Studio opens at, so the first clip lasts what the row's "{n}s clip" chip says
 * (4.0 s at 24 fps is 97 frames, not the old fixed 33 = 1.4 s). Rows without a duration keep the short default. */
export function defaultNumFramesFor(
  durationSeconds: number | null | undefined,
  fps: number = DEFAULT_VIDEO_FPS,
  grid?: FrameGrid | null,
): number {
  if (typeof durationSeconds !== "number" || !Number.isFinite(durationSeconds) || durationSeconds <= 0) {
    return clampNumFrames(DEFAULT_VIDEO_NUM_FRAMES, grid);
  }
  return clampNumFrames(durationSeconds * fps + 1, grid);
}


/** Parse "832x480" (or similar) into [width, height], falling back to defaults. */
export function parseRecommendedResolution(
  value: string | null | undefined,
  defaultWidth: number,
  defaultHeight: number,
): [number, number] {
  if (!value) return [defaultWidth, defaultHeight];
  const match = String(value).trim().match(/^(\d+)\s*[xX×]\s*(\d+)/);
  if (!match) return [defaultWidth, defaultHeight];
  const width = Number(match[1]);
  const height = Number(match[2]);
  if (!Number.isFinite(width) || !Number.isFinite(height)) return [defaultWidth, defaultHeight];
  if (width < 256 || width > MAX_VIDEO_SIDE || height < 256 || height > MAX_VIDEO_SIDE) {
    return [defaultWidth, defaultHeight];
  }
  return [width, height];
}
