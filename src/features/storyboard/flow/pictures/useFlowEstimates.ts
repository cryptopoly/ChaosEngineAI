/**
 * The estimates the Pictures and Clips steps show, asked from the estimate route by name, read again shortly after
 * the project changes (debounced, one request per name). A null request is not asked; its answer is null. Null
 * while loading or when the request failed; that one is made again (`askUntilAnswered`).
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../../api";
import type { StoryboardEstimate } from "../../../../api/storyboard";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import { askUntilAnswered } from "../../askUntilAnswered";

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
    const known: Partial<Record<K, StoryboardEstimate | null>> = {};
    const stop = askUntilAnswered(async () => {
      let answered = true;
      await Promise.all((Object.keys(requests) as K[]).map(async (name) => {
        if (known[name]) return;
        const body = requests[name];
        known[name] = null;
        if (!body || (body.shotIds && body.shotIds.length === 0)) return;
        try {
          known[name] = await estimateStoryboardBatch(projectId, body);
        } catch {
          answered = false;
        }
      }));
      if (live) setAnswers({ ...known });
      return answered;
    });
    return () => {
      live = false;
      stop();
    };
  }, [projectId, revision, key, enabled, engineChanges]); // requests is read through key
  return answers;
}
