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
import { ESTIMATE_DEBOUNCE_MS } from "../../useProjectEstimate";
import { estimatePlanned, priceMusic, type PlannedShots } from "./filmPrice";

/** The pauses before estimates that failed are asked for again; the last one repeats while the page is open and in view. */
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
  const engineChanges = useSdcppChanges();
  const plan = planned.shots;
  const planKey = plan ? `${plan.shots}x${plan.seconds}@${plan.refs}` : "";
  const musicKey = music ? `${music.model ?? ""}@${Math.round(music.seconds)}` : "";
  useEffect(() => {
    if (planned.loading) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const known: FilmTimes = { pictures: null, draftClips: null, fullClips: null, music: null };
    const ask = (tries: number) => {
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
      void Promise.all([
        line("pictures", () => batch("still", false)),
        line("draftClips", () => batch("clip", true)),
        line("fullClips", () => batch("clip", false)),
        line("music", () => (music ? priceMusic(projectId, music.model, music.seconds) : null)),
      ]).then(() => {
        if (!live) return;
        if (failed) later(tries + 1);
        if (!failed || tries >= RETRY_MS.length || Object.values(known).some(Boolean)) setTimes({ ...known });
      });
    };
    const later = (tries: number) => {
      const hidden = () => typeof document !== "undefined" && document.visibilityState === "hidden";
      timer = setTimeout(() => (hidden() ? later(tries) : ask(tries)), RETRY_MS[Math.min(tries, RETRY_MS.length) - 1]);
    };
    timer = setTimeout(() => ask(0), ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- shotIds, the plan and music are read through their keys
  }, [projectId, revision, key, planKey, planned.loading, musicKey, engineChanges]);
  return times;
}
