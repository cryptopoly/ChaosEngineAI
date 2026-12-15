/**
 * The estimate for "Make missing" on the open project (D-65 phase 3), read again shortly after the project
 * changes (debounced), so a new shot or a picked take updates the run bar without a request per keystroke.
 * The answer also prices both passes (`passes`): drafts for these shots and the final pass on the kept ones.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../api";
import type { StoryboardEstimate } from "../../api/storyboard";
import type { StoryboardBatchWhat } from "../../types";

export const ESTIMATE_DEBOUNCE_MS = 400;

export function useProjectEstimate(
  projectId: string,
  revision: number,
  shotIds: string[],
  enabled: boolean,
  /** The work to price: both halves of each shot (the run bar), or one batch's own (a step line's Make). */
  what: StoryboardBatchWhat = "both",
  draft?: boolean,
): StoryboardEstimate | null {
  const [estimate, setEstimate] = useState<StoryboardEstimate | null>(null);
  const key = shotIds.join(",");
  useEffect(() => {
    if (!enabled) {
      setEstimate(null);
      return;
    }
    let live = true;
    const timer = setTimeout(() => {
      estimateStoryboardBatch(projectId, draft === undefined ? { what, shotIds } : { what, shotIds, draft })
        .then((result) => live && setEstimate(result))
        .catch(() => live && setEstimate(null));
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [projectId, revision, key, enabled, what, draft]); // shotIds is read through key
  return estimate;
}
