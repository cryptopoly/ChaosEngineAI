import { useEffect, useState } from "react";
import { fetchVideoPosterBlobUrl } from "../../api";

/**
 * A saved clip's poster frame as an object URL (B1391): a small JPEG the backend makes once, so a card or a
 * thumbnail need not fetch the whole clip to show its first frame. One fetch per clip however many cards
 * show it. The few KB per poster stay in memory until the window closes; a failed fetch is forgotten, so a
 * later card tries again.
 */
const posters = new Map<string, Promise<string>>();

function posterUrl(artifactId: string): Promise<string> {
  let entry = posters.get(artifactId);
  if (!entry) {
    entry = fetchVideoPosterBlobUrl(artifactId);
    posters.set(artifactId, entry);
    entry.catch(() => posters.get(artifactId) === entry && posters.delete(artifactId));
  }
  return entry;
}

export interface VideoPoster {
  url: string | null;
  /** No poster can be had (no ffmpeg on this computer, an unreadable clip): fall back to the clip. */
  failed: boolean;
}

/** `enabled` false keeps the fetch back (a card that has not scrolled into view yet). */
export function useVideoPoster(artifactId: string | null, enabled = true): VideoPoster {
  const [state, setState] = useState<{ id: string | null; url: string | null; failed: boolean }>({ id: null, url: null, failed: false });
  useEffect(() => {
    if (!artifactId || !enabled) return undefined;
    let cancelled = false;
    posterUrl(artifactId)
      .then((url) => {
        if (!cancelled) setState({ id: artifactId, url, failed: false });
      })
      .catch(() => {
        if (!cancelled) setState({ id: artifactId, url: null, failed: true });
      });
    return () => {
      cancelled = true;
    };
  }, [artifactId, enabled]);
  return state.id === artifactId ? { url: state.url, failed: state.failed } : { url: null, failed: false };
}
