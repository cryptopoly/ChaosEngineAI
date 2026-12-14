/**
 * How many projects have a lead waiting for the owner (an approval or a question), for the dot on the Studio Projects
 * sidebar entry (D0230). Read with the one small status call the project list uses, every few seconds while the
 * window is in view.
 */
import { useEffect, useState } from "react";
import { fetchLeadStatuses } from "../../../api/storyboardLead";

const EVERY_MS = 8000;

export function countWaiting(statuses: Record<string, string>): number {
  return Object.values(statuses).filter((word) => word === "needsYou").length;
}

export function useLeadWaiting(enabled: boolean): number {
  const [waiting, setWaiting] = useState(0);
  useEffect(() => {
    if (!enabled) {
      setWaiting(0);
      return;
    }
    let live = true;
    const read = () => {
      if (typeof document !== "undefined" && document.hidden) return;
      fetchLeadStatuses()
        .then((statuses) => { if (live) setWaiting(countWaiting(statuses)); })
        .catch(() => undefined);  // the dot keeps its last word; the list page says what failed
    };
    read();
    const timer = window.setInterval(read, EVERY_MS);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [enabled]);
  return waiting;
}
