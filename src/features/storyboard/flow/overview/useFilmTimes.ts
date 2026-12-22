/**
 * The estimates behind "What it takes" on Overview, read again shortly after the project changes (debounced): the
 * pictures of every shot with the film's picture model, every clip at the draft size and at the film's size
 * (`/estimate`, `estimate.py`), and the music for the film plus its fade-out tail. Before the shots are written the
 * planned ones are priced, by the same calls as the "Do the rest for me" dialog (`filmPrice.ts`). A request that
 * fails (a busy backend runs into the time limit) is made again; its line is unknown until then, and nothing is guessed.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../../api";
import type { StoryboardEstimate } from "../../../../api/storyboard";
import { ESTIMATE_DEBOUNCE_MS } from "../../useProjectEstimate";
import { estimatePlanned, priceMusic, type PlannedShots } from "./filmPrice";

/** The pauses before estimates that failed are asked for again; after the last try their lines stay unknown. */
const RETRY_MS = [5000, 15000, 60000];

export interface FilmTimes {
  pictures: StoryboardEstimate | null;
  draftClips: StoryboardEstimate | null;
  fullClips: StoryboardEstimate | null;
  /** The time to make the music; null when not known or the film has none. */
  music: { seconds: number; measured: boolean } | null;
}

/** Null until the first answers are in. */
export function useFilmTimes(
  projectId: string,
  revision: number,
  shotIds: string[],
  planned: { shots: PlannedShots | null; loading: boolean },
  music: { model: string | null; seconds: number } | null,
): FilmTimes | null {
  const [times, setTimes] = useState<FilmTimes | null>(null);
  const key = shotIds.join(",");
  const plan = planned.shots;
  const planKey = plan ? `${plan.shots}x${plan.seconds}@${plan.refs}` : "";
  const musicKey = music ? `${music.model ?? ""}@${Math.round(music.seconds)}` : "";
  useEffect(() => {
    if (planned.loading) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const ask = (tries: number) => {
      const ids = key ? key.split(",") : [];
      let failed = false;
      const quiet = <T,>(promise: Promise<T>) => promise.catch(() => {
        failed = true;
        return null;
      });
      const batch = (what: "still" | "clip", draft: boolean) => {
        if (ids.length) return quiet(estimateStoryboardBatch(projectId, { what, shotIds: ids, draft, ...(what === "still" ? { referencesMade: true } : {}) }));
        return plan ? quiet(estimatePlanned(projectId, plan, what, draft)) : null;
      };
      void Promise.all([
        batch("still", false),
        batch("clip", true),
        batch("clip", false),
        music ? priceMusic(projectId, music.model, music.seconds) : null,
      ]).then(([pictures, draftClips, fullClips, made]) => {
        if (!live) return;
        const again = failed && tries < RETRY_MS.length;
        if (again) timer = setTimeout(() => ask(tries + 1), RETRY_MS[tries]);
        if (!again || pictures || draftClips || fullClips) setTimes({ pictures, draftClips, fullClips, music: made });
      });
    };
    timer = setTimeout(() => ask(0), ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- shotIds, the plan and music are read through their keys
  }, [projectId, revision, key, planKey, planned.loading, musicKey]);
  return times;
}
