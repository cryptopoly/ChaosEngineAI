/**
 * The estimates the Pictures and Clips steps show, asked from the estimate route by name, read again shortly after
 * the project changes (debounced, one request per name). A null request is not asked; its answer is null. Null
 * while loading or when the request failed.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../../api";
import type { StoryboardEstimate } from "../../../../api/storyboard";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import { ESTIMATE_DEBOUNCE_MS } from "../../useProjectEstimate";

export type EstimateBody = Parameters<typeof estimateStoryboardBatch>[1];

export function useFlowEstimates<K extends string>(
  projectId: string,
  revision: number,
  requests: Record<K, EstimateBody | null>,
  enabled = true,
): Partial<Record<K, StoryboardEstimate | null>> {
  const [answers, setAnswers] = useState<Partial<Record<K, StoryboardEstimate | null>>>({});
  const key = JSON.stringify(requests);
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    const timer = setTimeout(() => {
      const names = Object.keys(requests) as K[];
      void Promise.all(
        names.map(async (name) => {
          const body = requests[name];
          if (!body || (body.shotIds && body.shotIds.length === 0)) return [name, null] as const;
          try {
            return [name, await estimateStoryboardBatch(projectId, body)] as const;
          } catch {
            return [name, null] as const;
          }
        }),
      ).then((pairs) => {
        if (live) setAnswers(Object.fromEntries(pairs) as Partial<Record<K, StoryboardEstimate | null>>);
      });
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [projectId, revision, key, enabled, engineChanges]); // requests is read through key
  return answers;
}
