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
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import { askUntilAnswered, RETRY_MS } from "../../askUntilAnswered";
import { estimatePlanned, priceMusic, type PlannedShots } from "./filmPrice";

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
  const engineChanges = useSdcppChanges();
  const plan = planned.shots;
  const planKey = plan ? `${plan.shots}x${plan.seconds}@${plan.refs}` : "";
  const musicKey = music ? `${music.model ?? ""}@${Math.round(music.seconds)}` : "";
  useEffect(() => {
    if (planned.loading) return;
    let live = true;
    const known: FilmTimes = { pictures: null, draftClips: null, fullClips: null, music: null };
    const stop = askUntilAnswered(async (tries) => {
      const ids = key ? key.split(",") : [];
      let failed = false;
      const line = async <K extends keyof FilmTimes>(name: K, price: () => Promise<FilmTimes[K]> | FilmTimes[K]) => {
        if (known[name]) return;
        try {
          known[name] = await price();
        } catch {
          failed = true;
        }
      };
      const batch = (what: "still" | "clip", draft: boolean) => {
        if (ids.length) return estimateStoryboardBatch(projectId, { what, shotIds: ids, draft, ...(what === "still" ? { referencesMade: true } : {}) });
        return plan ? estimatePlanned(projectId, plan, what, draft) : null;
      };
      await Promise.all([
        line("pictures", () => batch("still", false)),
        line("draftClips", () => batch("clip", true)),
        line("fullClips", () => batch("clip", false)),
        line("music", () => (music ? priceMusic(projectId, music.model, music.seconds) : null)),
      ]);
      if (live && (!failed || tries >= RETRY_MS.length || Object.values(known).some(Boolean))) setTimes({ ...known });
      return !failed;
    });
    return () => {
      live = false;
      stop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- shotIds, the plan and music are read through their keys
  }, [projectId, revision, key, planKey, planned.loading, musicKey, engineChanges]);
  return times;
}
