/**
 * The estimates behind "What it takes" on Overview, read again shortly after the project changes (debounced): the
 * pictures of every shot with the film's picture model, every clip at the draft size and at the film's size
 * (`/estimate`, `estimate.py`), and the music for the film plus its fade-out tail (`/api/music/estimate`). A request
 * that fails leaves its line unknown; nothing is guessed here.
 */
import { useEffect, useState } from "react";
import { estimateMusicRun, estimateStoryboardBatch } from "../../../../api";
import type { StoryboardEstimate } from "../../../../api/storyboard";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import { ESTIMATE_DEBOUNCE_MS } from "../../useProjectEstimate";

export interface FilmTimes {
  pictures: StoryboardEstimate | null;
  draftClips: StoryboardEstimate | null;
  fullClips: StoryboardEstimate | null;
  /** Seconds to make the music; null when not known or the film has none. */
  music: number | null;
}

const EMPTY: FilmTimes = { pictures: null, draftClips: null, fullClips: null, music: null };

export function useFilmTimes(
  projectId: string,
  revision: number,
  shotIds: string[],
  music: { model: string | null; seconds: number } | null,
): FilmTimes {
  const [times, setTimes] = useState<FilmTimes>(EMPTY);
  const key = shotIds.join(",");
  const engineChanges = useSdcppChanges();
  const musicKey = music ? `${music.model ?? ""}@${Math.round(music.seconds)}` : "";
  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      const ids = key ? key.split(",") : [];
      const quiet = <T,>(promise: Promise<T>) => promise.catch(() => null);
      const none = Promise.resolve(null);
      void Promise.all([
        ids.length ? quiet(estimateStoryboardBatch(projectId, { what: "still", shotIds: ids, draft: false })) : none,
        ids.length ? quiet(estimateStoryboardBatch(projectId, { what: "clip", shotIds: ids, draft: true })) : none,
        ids.length ? quiet(estimateStoryboardBatch(projectId, { what: "clip", shotIds: ids, draft: false })) : none,
        music ? quiet(estimateMusicRun(music.model, Math.round(music.seconds), 1)) : none,
      ]).then(([pictures, draftClips, fullClips, made]) => {
        if (live) setTimes({ pictures, draftClips, fullClips, music: made?.estimate.seconds ?? null });
      });
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- shotIds and music are read through their keys
  }, [projectId, revision, key, musicKey, engineChanges]);
  return times;
}
