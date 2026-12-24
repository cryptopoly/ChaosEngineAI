/**
 * One point of the film's readiness (`backend_service/storyboard/readiness.py`) in the app's language, from its code and
 * its figures. The backend's English sentence is shown for a code we do not know, and when a figure is missing.
 */
import type { StoryboardReadinessItem } from "../../types";
import { saidText, type Say } from "../../utils/saidText";
import { clock } from "./song/songLogic";

function sayOf({ code, shotIds, action, data }: StoryboardReadinessItem): Say | Say[] | null {
  const n = shotIds.length;
  switch (code) {
    case "failed-shots":
      return n ? { key: action === "make-clips" ? "failed-clips" : "failed-pictures", n } : null;
    case "missing-clips":
      return n && data.total !== undefined ? { key: code, n, total: data.total } : null;
    case "stale-shots":
    case "lipsync-waiting":
    case "lipsync-no-singing":
    case "clip-sound-audible":
    case "clip-sound-muted":
      return n ? { key: code, n } : null;
    case "lipsync-gap":
      return data.number !== undefined ? { ...data, key: `${code}.${data.reason}` } : null;
    case "song-lines":
      return [...(data.lines ? [{ key: code, lines: data.lines }] : []), ...(data.beds ? [{ key: "song-beds" }] : [])];
    case "song-length":
      return { key: code, film: clock(Number(data.filmSeconds)), song: clock(Number(data.songSeconds)) };
    default:
      return { ...data, key: code };
  }
}

export function exportPointText(item: StoryboardReadinessItem): string {
  return saidText("studio:exportPoint.", sayOf(item), item.message);
}
