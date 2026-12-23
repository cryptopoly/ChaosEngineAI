/**
 * One price for one job (ST-12, ST-20): Overview's "What it takes" and the "Do the rest for me" dialog read a film's
 * shots before they are written, its length and its music's time from here, so both show the same figures. Shots and
 * clips are priced by `/estimate`, which reads this project's own takes first; music by this computer's own runs of
 * the model, else the model's figures with its load time (other renders run before it and take its memory).
 */
import { useEffect, useState } from "react";
import { estimateMusicRun, estimateStoryboardBatch } from "../../../../api";
import type { StoryboardEstimate } from "../../../../api/storyboard";
import { getStoryboardShotTemplates } from "../../../../api/storyboardPlan";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import type { StoryboardProject } from "../../../../types";
import { getScoreInfo } from "../timeline/timelineApi";
import { musicSecondsFor } from "./overviewLogic";

const quiet = <T,>(promise: Promise<T>) => promise.catch(() => null);

/** Seconds a shot is planned at before the writer writes them, when no shot list template lays them out. */
export const PLANNED_SHOT_SECONDS = 5;
/** Characters a cast the writer has not suggested yet is priced with. */
export const GUESSED_CAST = 2;
/** The most planned shots one estimate takes; a longer film is priced from this many. */
const MOST_PLANNED = 60;

export interface PlannedShots {
  shots: number;
  /** Seconds of each, on average. */
  seconds: number;
  refs: number;
}

/**
 * The shots the film will have before they are written: the ones its shot list template lays out (`slots`; a music
 * video's are cut to its song), else its length in shots of about `PLANNED_SHOT_SECONDS`. Every picture is made with
 * the whole cast as references, or the style picture in a film with no cast (the estimate caps them at what the
 * picture model takes, and counts written shots the same way: `estimate.coming_refs`). Null when neither says how
 * long the film is.
 */
export function plannedShots(project: StoryboardProject, slots: ReadonlyArray<{ seconds: number }> = []): PlannedShots | null {
  const film = slots.length ? slots.reduce((sum, slot) => sum + slot.seconds, 0) : project.plan?.filmSeconds ?? 0;
  if (!(film > 0)) return null;
  const shots = slots.length || Math.max(1, Math.round(film / PLANNED_SHOT_SECONDS));
  const cast = project.references.characters.filter((ref) => ref.name.trim() || ref.description.trim() || ref.images.length).length
    || (project.flow?.castSkipped ? 0 : GUESSED_CAST);
  const style = project.flow?.styleSkipped || (project.brand?.styleUse ?? "auto") !== "auto" ? 0 : 1;
  return { shots, seconds: Math.min(60, Math.max(0.5, film / shots)), refs: Math.min(8, cast || style) };
}

/** Style or cast pictures are still to be made. The pictures' time leaves them out on every screen; "Do the rest for
 * me" lists them as steps of their own. */
export function referencesLeft(project: StoryboardProject): boolean {
  const cast = project.references.characters.filter((ref) => ref.name.trim() || ref.description.trim() || ref.images.length);
  const style = !project.flow?.styleSkipped && !(project.references.styles ?? []).some((ref) => ref.images.length);
  return style || (cast.length ? cast.some((ref) => !ref.images.length) : !project.flow?.castSkipped);
}

/** The film's length: its shots', else the length asked, else the planned shots'; null when nothing says. */
export function filmSecondsOf(project: StoryboardProject, planned: PlannedShots | null): number | null {
  const shots = project.shots.reduce((sum, shot) => sum + shot.seconds, 0);
  return shots || project.plan?.filmSeconds || (planned ? planned.shots * planned.seconds : 0) || null;
}

/** The music's length for this film, or null while the film has none. */
export function filmMusicSeconds(project: StoryboardProject, planned: PlannedShots | null): number | null {
  const film = filmSecondsOf(project, planned);
  return film ? musicSecondsFor([film], null) : null;
}

/** The planned shots of a film with none written (null once it has shots); `loading` until the shot list template is read. */
export function usePlannedShots(project: StoryboardProject): { planned: PlannedShots | null; loading: boolean } {
  const unwritten = project.shots.length === 0;
  const [slots, setSlots] = useState<ReadonlyArray<{ seconds: number }> | null>(null);
  const engineChanges = useSdcppChanges(); // another clip model may run now, with other shot lengths
  useEffect(() => {
    if (!unwritten) return;
    let live = true;
    void quiet(getStoryboardShotTemplates(project.id)).then((info) => live && setSlots(info?.slots ?? []));
    return () => {
      live = false;
    };
  }, [project.id, project.revision, unwritten, engineChanges]);
  return unwritten
    ? { planned: slots ? plannedShots(project, slots) : null, loading: slots === null }
    : { planned: null, loading: false };
}

/** The estimate for planned shots' pictures or clips, for every one of them. */
export async function estimatePlanned(
  projectId: string, planned: PlannedShots, what: "still" | "clip", draft: boolean,
): Promise<StoryboardEstimate> {
  const shots = Math.min(MOST_PLANNED, planned.shots);
  const got = await estimateStoryboardBatch(projectId, { what, draft, planned: { ...planned, shots } });
  if (shots === planned.shots) return got;
  const all = (n: number | null | undefined) => (n == null ? null : (n * planned.shots) / shots);
  return {
    ...got, shots: planned.shots, stills: all(got.stills) ?? 0, clips: all(got.clips) ?? 0,
    seconds: all(got.seconds), stillSeconds: all(got.stillSeconds), clipSeconds: all(got.clipSeconds),
  };
}

/** The time to make `seconds` of music with the project's music model; null when none can run, an error when the backend does not say. */
export async function priceMusic(projectId: string, choice: string | null | undefined, seconds: number): Promise<{ seconds: number; measured: boolean } | null> {
  const info = await quiet(getScoreInfo(projectId));
  if (info && !info.model) return null;
  const own = info?.estimate;
  if (own?.basis === "measured" && own.seconds != null && info!.seconds > 0) {
    const load = own.coldSeconds ?? 0;  // counted once, whatever the length
    return { seconds: ((own.seconds - load) * Math.round(seconds)) / info!.seconds + load, measured: true };
  }
  const got = await estimateMusicRun(info?.model?.id ?? choice ?? null, Math.round(seconds), 1, undefined, null, true);
  return got.estimate.seconds > 0 ? { seconds: got.estimate.seconds, measured: false } : null;
}
