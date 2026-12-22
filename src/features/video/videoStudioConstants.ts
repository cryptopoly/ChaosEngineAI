import type { StepPresetId, StepPresets } from "../../utils/stepPresets";
import type React from "react";


export const KNOWN_INSTALLABLE_VIDEO_DEPS: ReadonlySet<string> = new Set([
  "imageio",
  "imageio-ffmpeg",
  "tiktoken",
  "sentencepiece",
  "protobuf",
  "ftfy",
]);


// Repos the mlx-video Apple Silicon engine supports natively. Mirrors
// _SUPPORTED_REPOS in backend_service/mlx_video_runtime.py — kept here
// so the Studio can decide when to surface the mlx-video chip without
// an extra capabilities round-trip. See FU-009 in FOLLOW_UPS.md.
//
// Today: LTX-2 prince-canuma pre-converted MLX repos only. Wan2.1/2.2
// require an explicit ``mlx_video.models.wan_2.convert`` step on raw HF
// weights (no pre-converted MLX repo today) — until that conversion is
// bundled, Wan paths use diffusers MPS.
export const MLX_VIDEO_SUPPORTED_REPOS: ReadonlySet<string> = new Set([
  "prince-canuma/LTX-2-distilled",
  "prince-canuma/LTX-2-dev",
  "prince-canuma/LTX-2.3-distilled",
  "prince-canuma/LTX-2.3-dev",
]);


export function isLtx2DistilledRepo(repo: string | null | undefined): boolean {
  return !!repo && repo.toLowerCase().startsWith("prince-canuma/ltx-2") && repo.toLowerCase().endsWith("-distilled");
}


// Quality presets: the model's own denoising step count, fewer or more (``stepPresets`` on its catalogue row).
// Frames are deliberately not part of the preset — frame count controls
// clip LENGTH, not image quality, and bundling it into "Draft/High/Max"
// confused users into thinking shorter clips were lower quality. Guidance
// is also omitted because each model has its own and presets shouldn't overwrite that.
export const QUALITY_PRESET_LABELS: Record<StepPresetId, { key: string; label: string }> = {
  fast: { key: "draft", label: "Draft" },
  balanced: { key: "standard", label: "Standard" },
  quality: { key: "high", label: "High" },
};

/** For a model that names no step count of its own (a Hub repo with no catalogue row). */
export const FALLBACK_STEP_PRESETS: StepPresets = { fast: 20, balanced: 30, quality: 40 };

// Numeric input handling that tolerates transient empty states during editing.
// The naive pattern ``onChange={e => setValue(Number(e.target.value) || fallback)}``
// treats an empty string as ``0`` and snaps back to the fallback — which means
// the user can never delete the last digit of a value (they see the default
// reappear). Instead we carry ``NaN`` as "user is mid-edit / field is empty",
// render it as "" in the input, and on blur snap to the fallback if still
// invalid. ``handleVideoGenerate`` + ``clampNumFrames`` defend against any
// ``NaN`` that slips through to the payload.
export function onNumericChange(
  event: React.ChangeEvent<HTMLInputElement>,
  setter: (value: number) => void,
): void {
  const raw = event.target.value;
  if (raw === "") {
    setter(Number.NaN);
    return;
  }
  const parsed = Number(raw);
  if (Number.isFinite(parsed)) setter(parsed);
}


export function onNumericBlur(
  current: number,
  setter: (value: number) => void,
  fallback: number,
  minimum: number = 1,
): void {
  if (!Number.isFinite(current) || current < minimum) setter(fallback);
}


export function displayNumber(value: number): number | string {
  return Number.isFinite(value) ? value : "";
}
