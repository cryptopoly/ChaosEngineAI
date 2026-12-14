/**
 * Projects the owner chose to make by hand (D0230): a project from "Blank or template", or one where "Work by hand
 * instead" was pressed. Until then the Overview's only bright button is "Start the lead"; after it the stage line's
 * own button shows there again. Remembered on this computer, like the Music video mark.
 */
const KEY = "chaos.storyboard.byHand";
const KEEP = 200;

function storage(): Storage | null {
  try {
    return typeof window !== "undefined" ? window.localStorage : null;
  } catch {
    return null;
  }
}

function read(): string[] {
  try {
    const parsed: unknown = JSON.parse(storage()?.getItem(KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === "string") : [];
  } catch {
    return [];
  }
}

export function markByHand(projectId: string): void {
  const ids = read().filter((id) => id !== projectId);
  ids.push(projectId);
  try {
    storage()?.setItem(KEY, JSON.stringify(ids.slice(-KEEP)));
  } catch {
    // not remembered: the stage line's button comes back the next time "Work by hand instead" is pressed
  }
}

export function isByHand(projectId: string | null | undefined): boolean {
  return Boolean(projectId) && read().includes(projectId as string);
}

/** On Overview, until the lead has started or the owner works by hand, the stage line carries no button. A paused
 * render keeps its Resume: nothing else on Overview carries it on. */
export function stageButtonHidden(input: { onOverview: boolean; leadStarted: boolean; byHand: boolean; paused?: boolean }): boolean {
  return input.onOverview && !input.leadStarted && !input.byHand && !input.paused;
}
