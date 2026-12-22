/**
 * Plays a rough cut (S9) in the app. Every file is fetched once (the project files route needs the API
 * token, so as blobs), soonest needed first and only a stretch ahead of the playhead (`aheadS`); play waits
 * where the next seconds are not here yet, and a file the network lost is asked for again. Sound is decoded and scheduled with Web Audio, sample-exact against the audio
 * clock: the audio clips and each clip's own sound (at the shot's gain and speed), fades, music ducked
 * under voice. The audio clock is the film clock; the picture follows it: each shot has its own muted
 * <video> (or picture) layered on the stage, shown, faded and kept in step from an animation frame, with
 * small drift taken up by the playback rate and large drift by a seek. The picture is drawn late by the
 * audio output latency so what is seen matches what is heard.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiFetch } from "../../../api";
import { storyboardFilePath } from "../../../api/storyboard";
import {
  DUCK_GAIN,
  duckWindows,
  envelopePoints,
  filesBetween,
  soundStart,
  sourceTimeAt,
  videoCorrection,
  visibleAt,
  type CutFile,
  type RoughCut,
} from "./roughCutLogic";

/** Seconds of lead before a scheduled start, so the first sample is never late. */
const START_LEAD_S = 0.06;
/** How far ahead an upcoming clip is cued to its first frame. */
const CUE_AHEAD_S = 1.5;
/** How often the readout (and anything else that renders) catches up with the clock while playing. */
const READOUT_MS = 100;
/** The backup step timer, for when animation frames are slowed. */
const STEP_MS = 40;
/** How far ahead a clip that has to seek is started, to cover the time it takes to start. */
const START_AHEAD_S = 0.03;
/** How long before its cut a hidden clip starts playing. */
const PREROLL_S = 0.07;
/** The film a long project loads ahead of the playhead: a window that keeps up with play and leaves the rest unread. */
export const LOAD_AHEAD_S = 20;
/** The seconds that must be here before play starts or goes on. */
const READY_S = 3;
/** The picture runs behind the sound by the output latency, so what was just heard is still needed. */
const BEHIND_S = 0.5;
/** Files fetched at a time. */
const FETCHES = 3;
/** How long after the last lost file a playing film asks for the lost ones again. */
const RETRY_MS = 5000;
/** The same for a play or a seek: a drag along the ruler is many seeks, and must not be as many requests. */
const PRESS_RETRY_MS = 1000;

/** The files the next seconds need. */
export interface RoughCutLoad {
  done: number;
  total: number;
  /** Project files that could not be read, for good or so far: their part plays blank or silent. */
  failed: string[];
}

/** How closely the picture follows the sound since the last play or seek (|video time - wanted time|). */
export interface DriftStats {
  p50S: number;
  p95S: number;
  /** Mean signed drift: positive when the picture runs ahead of the sound. */
  biasS: number;
  maxS: number;
  /** Seeks made to catch up. */
  seeks: number;
  samples: number;
  /** The audio output latency the picture is delayed by, seconds. */
  latencyS: number;
}

const NO_DRIFT: DriftStats = { p50S: 0, p95S: 0, biasS: 0, maxS: 0, seeks: 0, samples: 0, latencyS: 0 };
const MAX_DRIFT_SAMPLES = 4000;

function summarise(samples: number[], seeks: number, latencyS: number): DriftStats {
  if (!samples.length) return { ...NO_DRIFT, seeks, latencyS };
  const biasS = samples.reduce((sum, v) => sum + v, 0) / samples.length;
  const sorted = samples.map(Math.abs).sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  return { p50S: at(0.5), p95S: at(0.95), biasS, maxS: sorted[sorted.length - 1], seeks, samples: samples.length, latencyS };
}

export interface UseRoughCutResult {
  /** The start of the film has loaded; from then on it can play. */
  ready: boolean;
  load: RoughCutLoad;
  /** The next seconds at the playhead are still loading: play waits for them. */
  waiting: boolean;
  /** Playing, or waiting to. */
  playing: boolean;
  /** Film seconds, updated about ten times a second while playing. */
  timeS: number;
  /** Film seconds right now (for key presses that come faster than renders). */
  now: () => number;
  /** Object URL of a project file once loaded. */
  urlOf: (rel: string) => string | null;
  /** The stage registers each shot's layer (a video, a picture or a card) by shot id. */
  registerLayer: (shotId: string, el: HTMLElement | null) => void;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  seek: (timeS: number) => void;
  /** No Web Audio here: the picture plays, the sound does not. */
  silent: boolean;
  drift: DriftStats;
}

type AudioCtor = typeof AudioContext;

function audioContextClass(): AudioCtor | null {
  const w = globalThis as unknown as { AudioContext?: AudioCtor; webkitAudioContext?: AudioCtor };
  return w.AudioContext ?? w.webkitAudioContext ?? null;
}

/** A file's bytes; "failed" when it is not there to read, "lost" when no answer came or the server is in trouble. */
async function fetchProjectFile(projectId: string, rel: string): Promise<Blob | "failed" | "lost"> {
  try {
    const response = await apiFetch(storyboardFilePath(projectId, rel), { method: "GET" });
    if (response.ok) return await response.blob();
    return response.status >= 500 ? "lost" : "failed";
  } catch {
    return "lost";
  }
}

export interface RoughCutHooks {
  /** Called when playing reaches the end of the film (the Mixer loops from here). */
  onEnded?: () => void;
  /** Seconds of film to load ahead of the playhead; left out, the whole film loads (the Editor's strip draws its clips). */
  aheadS?: number;
}

/** "failed" is for good. A "lost" file is asked for again: "pending" after a press, and "again" by a film that plays on meanwhile. */
type FileState = "pending" | "done" | "failed" | "lost" | "again";

/** Play does not wait for it: it is read, or it could not be. */
const settled = (state: FileState | undefined) => state !== undefined && state !== "pending";

export function useRoughCut(projectId: string, cut: RoughCut, hooks: RoughCutHooks = {}): UseRoughCutResult {
  const { aheadS } = hooks;
  const [load, setLoad] = useState<RoughCutLoad>(() => ({ done: 0, total: filesBetween(cut, 0, READY_S).length, failed: [] }));
  const [ready, setReady] = useState(load.total === 0);
  const [waiting, setWaiting] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [timeS, setTimeS] = useState(0);
  const [drift, setDrift] = useState<DriftStats>(NO_DRIFT);
  const urls = useRef(new Map<string, string>());
  const buffers = useRef(new Map<string, AudioBuffer>());
  const fileState = useRef(new Map<string, FileState>());
  const fetching = useRef(0);
  /** Files whose last answer was not the file: named on the screen until they are read. */
  const missing = useRef(new Set<string>());
  const lostAt = useRef(-Infinity);
  const mounted = useRef(true);
  const layers = useRef(new Map<string, HTMLElement>());
  const ctxRef = useRef<AudioContext | null>(null);
  const master = useRef<GainNode | null>(null);
  const running = useRef<AudioScheduledSourceNode[]>([]);
  /** Where the clock and the film met when play last started; null while nothing moves. */
  const anchor = useRef<{ clock: number; film: number } | null>(null);
  /** Play was asked for: the clock runs, or it waits for files. */
  const asked = useRef(false);
  const timeRef = useRef(0);
  const readoutAt = useRef(0);
  const driftRef = useRef<{ samples: number[]; seeks: number }>({ samples: [], seeks: 0 });
  const hooksRef = useRef(hooks);
  hooksRef.current = hooks;

  // The audio context lives as long as the player.
  useEffect(() => {
    const Ctor = audioContextClass();
    if (!Ctor) return;
    const ctx = new Ctor();
    const gain = ctx.createGain();
    gain.connect(ctx.destination);
    ctxRef.current = ctx;
    master.current = gain;
    return () => {
      ctxRef.current = null;
      master.current = null;
      void ctx.close().catch(() => undefined);
    };
  }, []);

  // Object URLs and decoded sound live as long as the player.
  useEffect(() => {
    mounted.current = true;
    const madeUrls = urls.current;
    const decoded = buffers.current;
    const states = fileState.current;
    return () => {
      mounted.current = false;
      madeUrls.forEach((url) => URL.revokeObjectURL(url));
      madeUrls.clear();
      decoded.clear();
      states.clear();
    };
  }, []);

  const near = useCallback((t: number, ahead: number) => filesBetween(cut, t - BEHIND_S, t + ahead), [cut]);
  const here = useCallback(
    (t: number, ahead: number) => near(t, ahead).every((file) => settled(fileState.current.get(file.rel))),
    [near],
  );

  /** Tell the screen what the playhead waits for. */
  const report = useCallback(() => {
    const need = near(timeRef.current, READY_S);
    const done = need.filter((file) => settled(fileState.current.get(file.rel))).length;
    const failed = filesBetween(cut, 0, cut.total).map((file) => file.rel).filter((rel) => missing.current.has(rel));
    setLoad({ done, total: need.length, failed });
    // A film that plays waits for nothing, and a paused one only for the picture at the playhead.
    const awaited = asked.current ? need : near(timeRef.current, 0).filter((file) => file.url);
    setWaiting(!anchor.current && awaited.some((file) => !settled(fileState.current.get(file.rel))));
    if (done === need.length) setReady(true);
  }, [cut, near]);

  /** Fetch one file, and decode the sound of a clip or an audio file. */
  const readFile = useCallback(async (file: CutFile): Promise<FileState> => {
    const blob = await fetchProjectFile(projectId, file.rel);
    if (typeof blob === "string") return blob;
    if (!mounted.current) return "failed";
    if (file.url) urls.current.set(file.rel, URL.createObjectURL(blob));
    const ctx = ctxRef.current;
    if (!file.decode || !ctx) return "done";
    try {
      buffers.current.set(file.rel, await ctx.decodeAudioData(await blob.arrayBuffer()));
    } catch {
      // A clip with no sound track: its shot is silent, which is what the export does too.
      if (!file.url) return "failed";
    }
    return "done";
  }, [projectId]);

  /**
   * Start on what is not here yet: the next seconds first, then files not asked for before, then lost ones. Lost files
   * wait for the pause since the last loss to be over; once one of them comes the others are asked for too, those
   * behind the playhead with them.
   */
  const arrived = useRef<(rel: string) => void>(() => undefined);
  const fetchAhead = useCallback(() => {
    const t = timeRef.current;
    const retry = performance.now() - lostAt.current >= RETRY_MS;
    const film = filesBetween(cut, 0, cut.total);
    const lost = film.filter((file) => fileState.current.get(file.rel) === "lost");
    const ahead = aheadS === undefined ? film : near(t, aheadS);
    const unasked = ahead.filter((file) => !fileState.current.has(file.rel));
    for (const file of [...near(t, READY_S), ...unasked, ...ahead, ...lost]) {
      if (fetching.current >= FETCHES) return;
      const known = fileState.current.get(file.rel);
      if (known && !(known === "lost" && retry)) continue;
      fetching.current += 1;
      fileState.current.set(file.rel, known ? "again" : "pending");
      void readFile(file).then((state) => {
        fetching.current -= 1;
        if (!mounted.current) return;
        fileState.current.set(file.rel, state);
        if (state === "lost") lostAt.current = performance.now();
        if (state !== "done") missing.current.add(file.rel);
        else if (missing.current.delete(file.rel)) lostAt.current = -Infinity;
        arrived.current(file.rel);
      });
    }
  }, [cut, near, aheadS, readFile]);

  /**
   * A press asks for the lost files of the next seconds as if they were new, so play waits for their answer. Too soon
   * after the last loss, they are asked for once that second is over.
   */
  const pressed = useRef<ReturnType<typeof setTimeout>>();
  const forgetLost = useCallback((t: number) => {
    clearTimeout(pressed.current);
    const lost = near(t, READY_S).filter((file) => fileState.current.get(file.rel) === "lost");
    if (!lost.length) return;
    const wait = lostAt.current + PRESS_RETRY_MS - performance.now();
    if (wait <= 0) lost.forEach((file) => fileState.current.delete(file.rel));
    else pressed.current = setTimeout(() => {
      lostAt.current = -Infinity;
      fetchAhead();
    }, wait);
  }, [near, fetchAhead]);
  useEffect(() => () => clearTimeout(pressed.current), []);

  const latency = useCallback((): number => {
    const ctx = ctxRef.current as (AudioContext & { outputLatency?: number }) | null;
    if (!ctx) return 0;
    return (ctx.outputLatency || 0) + (ctx.baseLatency || 0);
  }, []);

  /** Film seconds now, as heard. */
  const clockNow = useCallback((): number => {
    const a = anchor.current;
    if (!a) return timeRef.current;
    const ctx = ctxRef.current;
    const now = ctx ? ctx.currentTime : performance.now() / 1000;
    return a.film + Math.max(0, now - a.clock);
  }, []);

  const stopSounds = useCallback(() => {
    for (const node of running.current) {
      try {
        node.stop();
        node.disconnect();
      } catch {
        // already stopped
      }
    }
    running.current = [];
  }, []);

  /** Schedule the sounds that are here, or `only` those of a file that just arrived. */
  const scheduleSounds = useCallback(
    (from: number, startAt: number, only?: string) => {
      const ctx = ctxRef.current;
      const out = master.current;
      if (!ctx || !out) return;
      const windows = duckWindows(cut);
      const at = (filmS: number) => startAt + Math.max(0, filmS - from);
      for (const sound of cut.sounds) {
        const buffer = buffers.current.get(sound.path);
        // Not one that is still arriving: it is scheduled once, when `arrived` says so.
        if (!buffer || fileState.current.get(sound.path) !== "done" || (only && sound.path !== only)) continue;
        const start = soundStart(sound, from, buffer.duration);
        if (!start || start.offset >= buffer.duration - 1e-3) continue;
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.playbackRate.value = sound.rate;
        if (sound.loop) {
          source.loop = true;
          source.loopStart = Math.min(sound.offset, buffer.duration);
          source.loopEnd = buffer.duration;
        }
        const env = ctx.createGain();
        const points = envelopePoints(sound, from);
        env.gain.setValueAtTime((points[0]?.value ?? 1) * sound.gain, at(points[0]?.t ?? from));
        for (const point of points.slice(1)) env.gain.linearRampToValueAtTime(point.value * sound.gain, at(point.t));
        source.connect(env);
        if (sound.duck && windows.length) {
          const duck = ctx.createGain();
          const inside = windows.some(([a, b]) => from >= a && from < b);
          duck.gain.setValueAtTime(inside ? DUCK_GAIN : 1, startAt);
          for (const [a, b] of windows) {
            if (a > from) duck.gain.setTargetAtTime(DUCK_GAIN, at(a), 0.01);
            if (b > from) duck.gain.setTargetAtTime(1, at(b), 0.1);
          }
          env.connect(duck);
          duck.connect(out);
        } else {
          env.connect(out);
        }
        // `duration` counts source seconds; a sped-up shot uses more source per film second.
        source.start(startAt + start.delay, start.offset, sound.loop ? undefined : start.length * sound.rate);
        if (sound.loop) source.stop(startAt + start.delay + start.length);
        running.current.push(source);
      }
    },
    [cut],
  );

  /** Show, fade and step every layer for film time `t`. */
  const paint = useCallback(
    (t: number, isPlaying: boolean) => {
      const visible = new Map(visibleAt(cut, t).map((layer) => [layer.piece.shotId, layer.opacity]));
      for (const piece of cut.pieces) {
        const el = layers.current.get(piece.shotId);
        if (!el) continue;
        const opacity = visible.get(piece.shotId);
        el.style.opacity = opacity === undefined ? "0" : String(opacity);
        el.style.visibility = opacity === undefined ? "hidden" : "visible";
        if (!(el instanceof HTMLVideoElement)) continue;
        if (opacity === undefined) {
          const lead = piece.start - t;
          // A clip takes about a tenth of a second to get going: start it, still hidden, just before its cut.
          if (isPlaying && lead > 0 && lead < PREROLL_S) {
            if (el.paused) {
              el.playbackRate = piece.speed;
              void el.play().catch(() => undefined);
            }
            continue;
          }
          if (!el.paused) el.pause();
          const upcoming = lead > 0 && lead < CUE_AHEAD_S;
          if (upcoming && Math.abs(el.currentTime - piece.sourceIn) > 0.05 && !el.seeking) el.currentTime = piece.sourceIn;
          continue;
        }
        const wanted = sourceTimeAt(piece, t);
        if (!isPlaying) {
          if (!el.paused) el.pause();
          if (Math.abs(el.currentTime - wanted) > 0.02) {
            if (!el.seeking) el.currentTime = wanted;
            // Quick steps: it is still on its way to an earlier one, so it goes on to the newest from there.
            else el.onseeked = () => {
              el.onseeked = null;
              if (!anchor.current) paint(timeRef.current, false);
            };
          }
          continue;
        }
        // At the end of its source the clip holds its last frame: play() there would start it over.
        if (Number.isFinite(el.duration) && wanted >= el.duration - 0.06) {
          if (!el.paused) el.pause();
          continue;
        }
        if (el.paused) {
          // A cued clip just starts; otherwise seek a little ahead, since starting takes a moment.
          if (Math.abs(el.currentTime - wanted) > 0.05) el.currentTime = wanted + START_AHEAD_S * piece.speed;
          el.playbackRate = piece.speed;
          void el.play().catch(() => undefined);
          continue;
        }
        if (el.seeking) continue;
        const fix = videoCorrection(el.currentTime, wanted, piece.speed);
        const stats = driftRef.current;
        if (stats.samples.length < MAX_DRIFT_SAMPLES) stats.samples.push(el.currentTime - wanted);
        if (fix.seek) {
          stats.seeks += 1;
          el.currentTime = wanted;
        }
        if (Math.abs(el.playbackRate - fix.rate) > 1e-3) el.playbackRate = fix.rate;
      }
    },
    [cut],
  );

  const pause = useCallback(() => {
    const t = Math.min(cut.total, clockNow());
    anchor.current = null;
    asked.current = false;
    stopSounds();
    timeRef.current = t;
    setPlaying(false);
    setTimeS(t);
    paint(t, false);
    report();
  }, [cut.total, clockNow, paint, report, stopSounds]);

  const playFrom = useCallback(
    (from: number) => {
      const start = from >= cut.total - 0.05 ? 0 : Math.max(0, from);
      stopSounds();
      anchor.current = null;
      asked.current = true;
      timeRef.current = start;
      setPlaying(true);
      setTimeS(start);
      fetchAhead();
      // Asked for here and not once the files are in: a window lets sound start only from a press.
      const ctx = ctxRef.current;
      if (ctx && ctx.state !== "running") void ctx.resume().catch(() => undefined);
      report();
      if (!here(start, READY_S)) {
        paint(start, false);
        return; // `arrived` goes on from here
      }
      const clock = ctx ? ctx.currentTime + START_LEAD_S : performance.now() / 1000 + START_LEAD_S;
      anchor.current = { clock, film: start };
      driftRef.current = { samples: [], seeks: 0 };
      scheduleSounds(start, clock);
    },
    [cut.total, fetchAhead, here, paint, report, scheduleSounds, stopSounds],
  );

  // A file is here: its sound joins the film that plays, or play goes on if it was waiting for it.
  arrived.current = (rel) => {
    if (anchor.current) {
      const ctx = ctxRef.current;
      const from = clockNow() + START_LEAD_S;
      if (ctx) scheduleSounds(from, anchor.current.clock + (from - anchor.current.film), rel);
    }
    fetchAhead();
    if (asked.current && !anchor.current) playFrom(timeRef.current);
    else report();
  };

  const play = useCallback(() => {
    if (!ready || cut.total <= 0) return;
    forgetLost(timeRef.current);
    playFrom(timeRef.current);
  }, [ready, cut.total, forgetLost, playFrom]);

  const toggle = useCallback(() => {
    if (asked.current) pause();
    else play();
  }, [pause, play]);

  const seek = useCallback(
    (to: number) => {
      const t = Math.max(0, Math.min(cut.total, to));
      forgetLost(t);
      if (asked.current) {
        playFrom(t);
        return;
      }
      timeRef.current = t;
      setTimeS(t);
      paint(t, false);
      fetchAhead();
      report();
    },
    [cut.total, fetchAhead, forgetLost, paint, playFrom, report],
  );

  // The frame loop: picture follows the clock; the readout catches up a few times a second. A timer runs
  // the same step too, because animation frames slow to about one a second in a window that is covered.
  useEffect(() => {
    if (!ready) return;
    let frame = 0;
    const step = () => {
      if (anchor.current) {
        const heard = clockNow();
        const seen = Math.max(0, heard - latency());
        if (heard >= cut.total) {
          pause();
          timeRef.current = cut.total;
          setTimeS(cut.total);
          hooksRef.current.onEnded?.();
        } else if (!here(heard, 0)) {
          playFrom(heard); // the files did not keep up: stop here until the next seconds are in
        } else {
          timeRef.current = heard;
          paint(seen, true);
          const now = performance.now();
          if (now - readoutAt.current >= READOUT_MS) {
            readoutAt.current = now;
            setTimeS(heard);
            fetchAhead();
            setDrift(summarise(driftRef.current.samples, driftRef.current.seeks, latency()));
          }
        }
      }
    };
    const tick = () => {
      step();
      frame = requestAnimationFrame(tick);
    };
    paint(timeRef.current, false);
    frame = requestAnimationFrame(tick);
    const timer = setInterval(step, STEP_MS);
    return () => {
      cancelAnimationFrame(frame);
      clearInterval(timer);
    };
  }, [ready, cut.total, clockNow, fetchAhead, here, latency, paint, pause, playFrom]);

  // The film is new, or changed while it plays (an edit in the Mixer): load what it needs and carry on from here.
  useEffect(() => {
    if (asked.current) playFrom(Math.min(clockNow(), cut.total));
    else {
      timeRef.current = Math.min(timeRef.current, cut.total);
      paint(timeRef.current, false);
      fetchAhead();
      report();
    }
  }, [cut, clockNow, fetchAhead, paint, playFrom, report]);

  // Stop the sound when the player goes away.
  useEffect(() => () => stopSounds(), [stopSounds]);

  const registerLayer = useCallback(
    (shotId: string, el: HTMLElement | null) => {
      if (el) {
        layers.current.set(shotId, el);
        if (el instanceof HTMLVideoElement) el.muted = true; // its sound comes through Web Audio
        if (!anchor.current) paint(timeRef.current, false); // while playing, the frame loop paints
      } else layers.current.delete(shotId);
    },
    [paint],
  );

  const urlOf = useCallback((rel: string) => urls.current.get(rel) ?? null, []);

  return {
    ready,
    load,
    waiting,
    playing,
    timeS,
    now: () => (anchor.current ? clockNow() : timeRef.current),
    urlOf,
    registerLayer,
    play,
    pause,
    toggle,
    seek,
    silent: audioContextClass() === null,
    drift,
  };
}
