/**
 * The time and memory of a variations request, asked from the estimate route with the count, the size and the take,
 * read again shortly after the request or the project changes (debounced). Null while it loads or when it failed; it is
 * then asked for again (`askUntilAnswered`).
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../api";
import type { StoryboardEstimate } from "../../../api/storyboard";
import { useSdcppChanges } from "../../../hooks/useSdcppInstall";
import { askUntilAnswered } from "../askUntilAnswered";
import type { VariationRequest } from "./variationsLogic";

export interface VariationEstimate {
  estimate: StoryboardEstimate | null;
  /** True from a change until its answer arrives. */
  loading: boolean;
}

export function useVariationEstimate(projectId: string, revision: number, request: VariationRequest | null): VariationEstimate {
  const [state, setState] = useState<VariationEstimate>({ estimate: null, loading: request !== null });
  const key = request ? JSON.stringify(request) : "";
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!request || request.shotIds.length === 0) {
      setState({ estimate: null, loading: false });
      return;
    }
    let live = true;
    setState((current) => (current.loading ? current : { ...current, loading: true }));
    const stop = askUntilAnswered(async () => {
      const estimate = await estimateStoryboardBatch(projectId, request).catch(() => null);
      if (live) setState({ estimate, loading: false });
      return estimate !== null;
    });
    return () => {
      live = false;
      stop();
    };
  }, [projectId, revision, key, engineChanges]); // request is read through key
  return state;
}
