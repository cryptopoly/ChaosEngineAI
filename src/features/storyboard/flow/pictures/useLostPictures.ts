/**
 * The shots that lost their clip's file and their picture's too (ST-7). The backend marks a shot `missing` when what
 * it plays is gone (`store.check_media`): for a clip, its picture may still be there, and then only the clip is made
 * again. Each such picture is looked for once; a film with no lost clip asks for nothing.
 */
import { useEffect, useState } from "react";
import { fetchStoryboardFileBlobUrl } from "../../../../api";
import type { StoryboardProject } from "../../../../types";
import { activeTakeOf } from "../../storyboardLogic";
import { lostFiles } from "./makingLogic";

const NONE: ReadonlySet<string> = new Set();

export function useLostPictures(project: Pick<StoryboardProject, "id" | "shots">): ReadonlySet<string> {
  const [gone, setGone] = useState(NONE);
  const asked = JSON.stringify(project.shots.flatMap((shot) => {
    const still = lostFiles(shot).clip ? activeTakeOf(shot)?.still : null;
    return still ? [[shot.id, still]] : [];
  }));
  useEffect(() => {
    const pairs = JSON.parse(asked) as [string, string][];
    if (pairs.length === 0) {
      setGone(NONE);
      return;
    }
    let live = true;
    void Promise.all(pairs.map(async ([id, still]) => {
      try {
        URL.revokeObjectURL(await fetchStoryboardFileBlobUrl(project.id, still, 256));
        return null;
      } catch (error) {
        return (error as { status?: number }).status === 404 ? id : null;
      }
    })).then((ids) => {
      if (live) setGone(new Set(ids.filter((id): id is string => id !== null)));
    });
    return () => {
      live = false;
    };
  }, [project.id, asked]);
  return gone;
}
