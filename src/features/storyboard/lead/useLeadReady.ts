/** The ready check for Film setup (D0230), read again whenever the film's format, its models or the chat model change,
 * and when stable-diffusion.cpp was installed or removed (D0297). */
import { useEffect, useState } from "react";
import { fetchLeadReady, type LeadReady } from "../../../api/storyboardLead";
import { useSdcppChanges } from "../../../hooks/useSdcppInstall";

export function useLeadReady(projectId: string, key: string, enabled: boolean, fetchReady = fetchLeadReady): LeadReady | null {
  const [ready, setReady] = useState<LeadReady | null>(null);
  const engineChanges = useSdcppChanges();
  useEffect(() => {
    if (!enabled) return;
    let stale = false;
    fetchReady(projectId)
      .then((next) => {
        if (!stale) setReady(next);
      })
      .catch(() => undefined);  // unknown: the list says it is still checking, and Start stays off
    return () => {
      stale = true;
    };
  }, [projectId, key, enabled, fetchReady, engineChanges]);
  return ready;
}
