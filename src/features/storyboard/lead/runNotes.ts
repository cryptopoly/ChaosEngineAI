/**
 * What a stopped or finished run leaves for the owner, shown in the run's card under the step line: the Writer's picks
 * it made, counted per step with a link to that step, and the run's own notes (pictures made without the cast picture,
 * a shot that took several tries or failed, no music model). Also where a put-away card is remembered, per run.
 */
import type { LeadNote, RestStepId } from "../../../api/storyboardLead";
import type { StoryboardProject } from "../../../types";

export interface RunPicks {
  step: RestStepId;
  n: number;
}

/** The Writer's picks in the project, per step, in the steps' order; steps with none are left out. */
export function writerPicksByStep(project: Pick<StoryboardProject, "flow" | "references" | "shots" | "audio">): RunPicks[] {
  const picks = new Set(project.flow?.writerPicks ?? []);
  if (picks.size === 0) return [];
  const count: Record<RestStepId, number> = { style: 0, cast: 0, shots: 0, pictures: 0, clips: 0, timeline: 0 };
  const candidates = (refs: Array<{ candidates?: Array<{ id: string }> }>) =>
    refs.reduce((n, ref) => n + (ref.candidates ?? []).filter((c) => picks.has(c.id)).length, 0);
  count.style = candidates(project.references.styles ?? []);
  count.cast = candidates(project.references.characters ?? []);
  for (const shot of project.shots) {
    for (const take of shot.takes) {
      // A take the run made has its picture and, once the clip is made, its clip: one pick on each step (run 2
      // counted every picture under Clips once its clip was made).
      if (!picks.has(take.id)) continue;
      if (take.still) count.pictures += 1;
      if (take.clip) count.clips += 1;
    }
  }
  count.timeline = (project.audio ?? []).filter((clip) => picks.has(clip.id)).length;
  return (Object.keys(count) as RestStepId[]).filter((step) => count[step] > 0).map((step) => ({ step, n: count[step] }));
}

/** The card shows notes once the run has stopped or finished, when there is anything to say. */
export function hasRunNotes(picks: readonly RunPicks[], notes: readonly LeadNote[] | undefined): boolean {
  return picks.length > 0 || Boolean(notes?.length);
}

const storeKey = (projectId: string) => `chaosengine.runCard.dismissed.${projectId}`;

/** The run whose card the owner put away in this project (its id and stop time), kept across reloads. */
export function readDismissed(projectId: string): string | null {
  try {
    return window.localStorage.getItem(storeKey(projectId));
  } catch {
    return null;
  }
}

export function writeDismissed(projectId: string, runKey: string): void {
  try {
    window.localStorage.setItem(storeKey(projectId), runKey);
  } catch {
    // Private mode or a full store: the card is put away for this visit only.
  }
}
