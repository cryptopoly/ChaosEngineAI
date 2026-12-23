/**
 * FU-191, D0230: what the screen needs to show a project lead's run (the Keep going controller in the backend):
 * the hours a "carry on without asking" grant may last, and the text of an app step in the thread. Pure helpers for vitest.
 */
export const KEEP_GOING_DEFAULT_HOURS = 2;
export const KEEP_GOING_MAX_HOURS = 12;

export function clampHours(value: number): number {
  if (!Number.isFinite(value)) return KEEP_GOING_DEFAULT_HOURS;
  return Math.max(1, Math.min(KEEP_GOING_MAX_HOURS, Math.round(value)));
}

/** Hours and minutes left of a grant, or null when unknown. */
export function formatTimeLeft(seconds: number | null | undefined): { hours: number; minutes: number } | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return null;
  const minutes = Math.floor(seconds / 60);
  return { hours: Math.floor(minutes / 60), minutes: minutes % 60 };
}

/** A nudge's text without its first line ("Keep going (automatic message 3 of 20 ...)."): the thread shows
 * that as the bubble's label instead. */
export function nudgeBody(text: string): string {
  const lines = text.split("\n");
  return lines.length > 1 && /^Keep going \(/.test(lines[0]) ? lines.slice(1).join("\n") : text;
}
