/** Play, stop, seek and the playhead of the Mixer, for what the transport plays: the rough cut or the rendered preview. */
import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import type { StoryboardProject, StoryboardTimeline } from "../../../types";
import { readoutDue } from "./mixerLogic";
import { useMixerRoughCut } from "./useMixerRoughCut";

export const LABEL_COLUMN_PX = 120;

export function useMixerPlayhead({ project, timeline, hasPreview, pxPerSecond, scroller }: {
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  hasPreview: boolean;
  pxPerSecond: number;
  /** The timeline's scrolling box: it follows the playhead. */
  scroller: RefObject<HTMLDivElement | null>;
}) {
  const [timeS, setTimeS] = useState(0);
  const [videoPlaying, setVideoPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const loopRef = useRef(loop);
  loopRef.current = loop;
  // What the transport plays: the rough cut from the takes (no render needed), or the rendered preview file.
  const [source, setSource] = useState<"cut" | "render">("cut");
  const video = useRef<HTMLVideoElement>(null);
  const line = useRef<HTMLDivElement>(null);
  const now = useRef(0);
  const readoutAt = useRef(0);
  const ppsRef = useRef(pxPerSecond);
  ppsRef.current = pxPerSecond;

  const { cut, player: cutPlayer } = useMixerRoughCut(project, timeline, loopRef);
  const total = timeline.total;
  const onCut = source === "cut" || !hasPreview;
  const playing = onCut ? cutPlayer.playing : videoPlaying;

  /**
   * The playhead line moves every frame through a CSS variable, with no render; the number and everything
   * else that reads the playhead catch up at most ten times a second (at once when it is not playing).
   */
  const move = useCallback((toS: number, immediate: boolean) => {
    now.current = toS;
    line.current?.style.setProperty("--playhead-x", String(toS * ppsRef.current));
    const at = performance.now();
    if (immediate || readoutDue(readoutAt.current, at)) {
      readoutAt.current = at;
      setTimeS(toS);
    }
  }, []);

  // The playhead follows the video (or the rough cut's clock) while it plays.
  const cutNow = cutPlayer.now;
  const cutNowRef = useRef(cutNow);
  cutNowRef.current = cutNow;
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      if (onCut) move(cutNowRef.current(), false);
      else if (video.current) move(video.current.currentTime, false);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, onCut, move]);
  // When the rough cut stops by itself (the end of the film), the playhead shows where.
  const cutPlaying = cutPlayer.playing;
  useEffect(() => {
    if (!cutPlaying && onCut) move(cutNowRef.current(), true);
  }, [cutPlaying, onCut, move]);

  // Keep the playhead on screen while it moves.
  useEffect(() => {
    const el = scroller.current;
    if (!el || !playing) return;
    const x = timeS * pxPerSecond;
    const view = el.clientWidth - LABEL_COLUMN_PX;
    if (x < el.scrollLeft || x > el.scrollLeft + view - 24) el.scrollLeft = Math.max(0, x - 48);
  }, [timeS, playing, pxPerSecond, scroller]);

  const seek = useCallback(
    (toS: number) => {
      const next = Math.max(0, Math.min(total, toS));
      move(next, true);
      cutPlayer.seek(next);
      const el = video.current;
      if (el && Number.isFinite(el.duration)) el.currentTime = Math.min(next, el.duration);
    },
    [total, move, cutPlayer],
  );

  const toggle = useCallback(async () => {
    if (onCut) {
      if (!cutPlayer.playing) cutPlayer.seek(now.current);
      cutPlayer.toggle();
      return;
    }
    const el = video.current;
    if (!el) return;
    if (!el.paused) {
      el.pause();
      return;
    }
    try {
      if (el.ended || el.currentTime >= el.duration - 0.05) el.currentTime = 0;
      await el.play();
    } catch {
      setVideoPlaying(false);
    }
  }, [onCut, cutPlayer]);

  const stop = useCallback(() => {
    cutPlayer.pause();
    cutPlayer.seek(0);
    const el = video.current;
    if (el) {
      el.pause();
      el.currentTime = 0;
    }
    setVideoPlaying(false);
    move(0, true);
  }, [move, cutPlayer]);

  function chooseSource(next: "cut" | "render") {
    if (next === source) return;
    cutPlayer.pause();
    video.current?.pause();
    setSource(next);
  }

  return {
    cut,
    cutPlayer,
    onCut,
    playing,
    canPlay: onCut ? cut.total > 0 && cutPlayer.ready : hasPreview,
    loop,
    /** What the number says: at most ten times a second behind ``now`` while it plays. */
    timeS,
    now,
    line,
    seek,
    toggle,
    stop,
    chooseSource,
    toggleLoop: () => setLoop((on) => !on),
    /** For the ``<video>`` of the rendered preview. */
    videoProps: {
      ref: video,
      loop,
      onPlay: () => setVideoPlaying(true),
      onPause: (event: { currentTarget: HTMLVideoElement }) => {
        setVideoPlaying(false);
        move(event.currentTarget.currentTime, true);
      },
      onEnded: () => setVideoPlaying(false),
      onSeeked: (event: { currentTarget: HTMLVideoElement }) => move(event.currentTarget.currentTime, true),
      onTimeUpdate: (event: { currentTarget: HTMLVideoElement }) => move(event.currentTarget.currentTime, false),
    },
  };
}

export type MixerPlayhead = ReturnType<typeof useMixerPlayhead>;
