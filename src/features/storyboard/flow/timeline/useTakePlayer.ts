/**
 * Plays one music take at a time from the Music Library (the audio route needs the bearer token, so the file is
 * fetched as a Blob). Playing another take, or leaving the screen, stops the one playing and frees its file.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchMusicAudioBlob } from "../../../../api/music";

export interface TakePlayer {
  playingId: string | null;
  loadingId: string | null;
  error: string | null;
  toggle: (id: string) => void;
}

export function useTakePlayer(): TakePlayer {
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const url = useRef<string | null>(null);
  const wanted = useRef<string | null>(null);

  const stop = useCallback(() => {
    audio.current?.pause();
    audio.current = null;
    if (url.current) URL.revokeObjectURL(url.current);
    url.current = null;
    setPlayingId(null);
  }, []);

  useEffect(() => () => {
    wanted.current = null;
    stop();
  }, [stop]);

  const toggle = useCallback(
    (id: string) => {
      if (playingId === id) {
        wanted.current = null;
        stop();
        return;
      }
      stop();
      wanted.current = id;
      setLoadingId(id);
      setError(null);
      fetchMusicAudioBlob(id)
        .then(async (blob) => {
          if (wanted.current !== id) return;
          url.current = URL.createObjectURL(blob);
          const element = new Audio(url.current);
          audio.current = element;
          element.onended = () => {
            if (audio.current === element) stop();
          };
          setPlayingId(id);
          await element.play();
        })
        .catch((err: unknown) => {
          if (wanted.current !== id) return;
          stop();
          setError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => setLoadingId((current) => (current === id ? null : current)));
    },
    [playingId, stop],
  );

  return { playingId, loadingId, error, toggle };
}
