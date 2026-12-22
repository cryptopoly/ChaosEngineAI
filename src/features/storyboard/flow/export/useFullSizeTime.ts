/**
 * The time to make the draft-size clips again at the film's size, for the drafts line on Export: the backend's
 * estimate of a clip run over those shots at full size (`/estimate`, `draft: false`), measured when this computer has
 * made clips with the model before. Null while it is read, when it fails, or when there are no drafts.
 */
import { useEffect, useState } from "react";
import { estimateStoryboardBatch } from "../../../../api";
import { useSdcppChanges } from "../../../../hooks/useSdcppInstall";
import { ESTIMATE_DEBOUNCE_MS } from "../../useProjectEstimate";

export function useFullSizeTime(projectId: string, revision: number, shotIds: string[]): { seconds: number; measured: boolean } | null {
  const [time, setTime] = useState<{ key: string; value: { seconds: number; measured: boolean } | null } | null>(null);
  const key = `${revision}:${shotIds.join(",")}`;
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!shotIds.length) return;
    let live = true;
    const timer = setTimeout(() => {
      estimateStoryboardBatch(projectId, { what: "clip", shotIds, draft: false })
        .then((est) => {
          const seconds = est.clipSeconds ?? est.seconds;
          if (live) setTime({ key, value: seconds != null ? { seconds, measured: est.basis === "measured" } : null });
        })
        .catch(() => live && setTime({ key, value: null }));
    }, ESTIMATE_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [projectId, key, engineChanges]);
  return shotIds.length && time?.key === key ? time.value : null;
}
