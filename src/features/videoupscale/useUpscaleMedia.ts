/**
 * The before/after media of a finished upscale job: the first frame of the input and of the output (PNG), and
 * both films, loaded at once for a short job and on Play the result for a long one. The backend answers 404 once it has restarted after the job
 * (its work folder is removed); a URL then stays null and the card falls back to its placeholder.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchVideoUpscaleFileUrl, fetchVideoUpscaleFrameUrl, type VideoUpscaleJob } from "../../api";
import { NO_MEDIA, type UpscaleMediaView } from "./upscaleLogic";

/** Longer films (about five minutes) wait for Play: both are held in memory while they play. */
const AUTO_PLAY_FRAMES = 9000;

export function useUpscaleMedia(job: Pick<VideoUpscaleJob, "id" | "state" | "framesTotal"> | null): UpscaleMediaView & { play: () => void } {
  const jobId = job && job.state === "done" ? job.id : null;
  const [frames, setFrames] = useState<{ input: string | null; output: string | null; loading: boolean }>({ input: null, output: null, loading: false });
  const [film, setFilm] = useState<Pick<UpscaleMediaView, "inputPlayUrl" | "playUrl" | "playState" | "playError">>({ inputPlayUrl: null, playUrl: null, playState: "idle", playError: null });

  useEffect(() => {
    setFrames({ input: null, output: null, loading: Boolean(jobId) });
    if (!jobId) return undefined;
    let cancelled = false;
    const made: string[] = [];
    const take = (side: "input" | "output") =>
      fetchVideoUpscaleFrameUrl(jobId, side)
        .then((url) => {
          if (url && cancelled) URL.revokeObjectURL(url);
          else if (url) made.push(url);
          return cancelled ? null : url;
        })
        .catch(() => null);
    Promise.all([take("input"), take("output")]).then(([input, output]) => {
      if (!cancelled) setFrames({ input, output, loading: false });
    });
    return () => {
      cancelled = true;
      made.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [jobId]);

  const [asked, setAsked] = useState(false);
  // A long film is fetched on request only: it can be gigabytes.
  const auto = Boolean(job && job.framesTotal <= AUTO_PLAY_FRAMES);
  const current = useRef<string | null>(jobId);
  useEffect(() => {
    current.current = jobId;
    setAsked(false);
    setFilm({ inputPlayUrl: null, playUrl: null, playState: "idle", playError: null });
    return () => {
      current.current = null;
    };
  }, [jobId]);
  const { playUrl, inputPlayUrl } = film;
  useEffect(() => () => {
    if (playUrl) URL.revokeObjectURL(playUrl);
    if (inputPlayUrl) URL.revokeObjectURL(inputPlayUrl);
  }, [playUrl, inputPlayUrl]);

  const load = useCallback(() => {
    if (!jobId) return;
    setFilm({ inputPlayUrl: null, playUrl: null, playState: "loading", playError: null });
    // The film is what matters: an original that cannot be played keeps its first frame.
    Promise.all([fetchVideoUpscaleFileUrl(jobId), fetchVideoUpscaleFileUrl(jobId, "input").catch(() => null)])
      .then(([url, inputPlayUrl]) => {
        if (current.current !== jobId) {
          if (url) URL.revokeObjectURL(url); // the person moved to another job meanwhile
          if (inputPlayUrl) URL.revokeObjectURL(inputPlayUrl);
          return;
        }
        setFilm(url ? { inputPlayUrl, playUrl: url, playState: "idle", playError: null } : { inputPlayUrl: null, playUrl: null, playState: "missing", playError: null });
      })
      .catch((err: unknown) => {
        if (current.current === jobId) setFilm({ inputPlayUrl: null, playUrl: null, playState: "error", playError: err instanceof Error ? err.message : String(err) });
      });
  }, [jobId]);

  useEffect(() => {
    if (auto) load();
  }, [auto, load]);
  const play = useCallback(() => {
    setAsked(true);
    load();
  }, [load]);

  return jobId ? { inputFrameUrl: frames.input, outputFrameUrl: frames.output, loading: frames.loading, ...film, asked, play } : { ...NO_MEDIA, play };
}
