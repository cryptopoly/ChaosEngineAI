/**
 * The quality presets of a model as step counts. The backend works them out from the row's own count
 * (`stepPresets` on each catalogue row, `helpers/step_presets.py`); nothing here has a number of its own.
 */
export interface StepPresets {
  fast: number;
  /** The row's own count: what its authors ask for. */
  balanced: number;
  quality: number;
}

export type StepPresetId = keyof StepPresets;

/** The presets to show, slowest last. One that runs the same count as Balanced is no choice, so it is left out. */
export function offeredStepPresets(presets: StepPresets): { id: StepPresetId; steps: number }[] {
  return (["fast", "balanced", "quality"] as const)
    .filter((id) => id === "balanced" || presets[id] !== presets.balanced)
    .map((id) => ({ id, steps: presets[id] }));
}
