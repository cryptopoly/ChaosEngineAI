/**
 * The time and memory of a variations request, asked from the estimate route with the count, the size and the take,
 * read again shortly after the request or the project changes (debounced). Null while it loads or when it failed.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../api";
import type { StoryboardEstimate } from "../../../api/storyboard";
import { useSdcppChanges } from "../../../hooks/useSdcppInstall";
import { ESTIMATE_DEBOUNCE_MS } from "../useProjectEstimate";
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
    const timer = setTimeout(() => {
      estimateStoryboardBatch(projectId, request)
        .then((estimate) => live && setState({ estimate, loading: false }))
        .catch(() => live && setState({ estimate: null, loading: false }));
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [projectId, revision, key, engineChanges]); // request is read through key
  return state;
}
