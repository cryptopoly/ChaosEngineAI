/**
 * Estimates for one shot's actions in the shot drawer: Make this shot, and Redo clip only / Redo still only (S11).
 * Read again shortly after the project changes (debounced). A kind that cannot be priced comes back with
 * `seconds: null` (and `missing` naming the model to install); a failed request leaves that kind null until it is
 * made again (`askUntilAnswered`).
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../api";
import type { StoryboardEstimate } from "../../api/storyboard";
import { useSdcppChanges } from "../../hooks/useSdcppInstall";
import type { StoryboardBatchWhat } from "../../types";
import { askUntilAnswered } from "./askUntilAnswered";

export type ShotEstimates = Partial<Record<StoryboardBatchWhat, StoryboardEstimate | null>>;

export function useShotEstimates(
  projectId: string,
  revision: number,
  shotId: string,
  kinds: StoryboardBatchWhat[],
  enabled: boolean,
): ShotEstimates {
  const [estimates, setEstimates] = useState<ShotEstimates>({});
  const key = kinds.join(",");
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!enabled || kinds.length === 0) {
      setEstimates({});
      return;
    }
    let live = true;
    const known: ShotEstimates = {};
    const stop = askUntilAnswered(async () => {
      await Promise.all(kinds.map(async (what) => {
        known[what] ??= await estimateStoryboardBatch(projectId, { what, shotIds: [shotId] }).catch(() => null);
      }));
      if (live) setEstimates({ ...known });
      return kinds.every((what) => known[what]);
    });
    return () => {
      live = false;
      stop();
    };
  }, [projectId, revision, shotId, key, enabled, engineChanges]); // kinds is read through key
  return estimates;
}
