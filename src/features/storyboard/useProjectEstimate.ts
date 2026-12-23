/**
 * The estimate for "Make missing" on the open project (D-65 phase 3), read again shortly after the project
 * changes (debounced), so a new shot or a picked take updates the run bar without a request per keystroke. Like every
 * figure of a film it is read again when stable-diffusion.cpp was installed or removed (`useSdcppChanges`, D0297).
 * The answer also prices both passes (`passes`): drafts for these shots and the final pass on the kept ones.
 * A request that fails is made again (`askUntilAnswered`); the estimate is null until then.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../api";
import type { StoryboardEstimate } from "../../api/storyboard";
import { useSdcppChanges } from "../../hooks/useSdcppInstall";
import type { StoryboardBatchWhat } from "../../types";
import { askUntilAnswered } from "./askUntilAnswered";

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
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!enabled) {
      setEstimate(null);
      return;
    }
    let live = true;
    const stop = askUntilAnswered(async () => {
      const result = await estimateStoryboardBatch(projectId, draft === undefined ? { what, shotIds } : { what, shotIds, draft }).catch(() => null);
      if (live) setEstimate(result);
      return result !== null;
    });
    return () => {
      live = false;
      stop();
    };
  }, [projectId, revision, key, enabled, what, draft, engineChanges]); // shotIds is read through key
  return estimate;
}
