/** The shot list checks (B1488) for the project as it is now: read again whenever the revision changes. */
import { useEffect, useState } from "react";
import { getShotChecks, type ShotCheckNote } from "../../../../api/storyboardChecks";

export function useShotChecks(projectId: string, revision: number, enabled = true): ShotCheckNote[] {
  const [notes, setNotes] = useState<ShotCheckNote[]>([]);
  useEffect(() => {
    if (!enabled) {
      setNotes([]);
      return;
    }
    let live = true;
    getShotChecks(projectId)
      .then((checks) => { if (live) setNotes(checks.notes); })
      .catch(() => { if (live) setNotes([]); });  // an older backend has no checks: show none
    return () => { live = false; };
  }, [projectId, revision, enabled]);
  return notes;
}
