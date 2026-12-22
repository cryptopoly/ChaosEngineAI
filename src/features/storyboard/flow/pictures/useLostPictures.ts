/**
 * The shots that lost their clip's file and their picture's too (ST-7). The backend marks a shot `missing` when what
 * it plays is gone (`store.check_media`): for a clip, its picture may still be there, and then only the clip is made
 * again. Each such picture is looked for once; a film with no lost clip asks for nothing.
 */
import { useEffect, useState } from "react";
import type { StoryboardProject } from "../../../../types";
import { projectFileOrGone } from "../../ProjectMedia";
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
    setGone(NONE);
    let live = true;
    for (const [id, still] of pairs) {
      void projectFileOrGone(project.id, still, 256, () => live).then((url) => {
        if (url) URL.revokeObjectURL(url);
        else if (live) setGone((before) => new Set([...before, id]));
      });
    }
    return () => {
      live = false;
    };
  }, [project.id, asked]);
  return gone;
}
