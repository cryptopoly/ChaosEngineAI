import { useEffect, useRef, useState } from "react";
import { callIsOpen, claimMicrophone, startMicCapture, wavSeconds, type MicCapture } from "./audio";
import { keepPage } from "./keepPage";
import { voiceStore } from "./voiceStore";

/** ``left``: what showed the recording went out of sight (another page, another tab of Voice Studio, a voice call). */
export type RecordingEnd = "stop" | "limit" | "left";

export interface Recording {
  /** 16 kHz mono WAV. */
  blob: Blob;
  seconds: number;
  end: RecordingEnd;
  /** What ``start`` was told: for a dictation the chat that was open then. */
  startedIn?: string | null;
}

export interface RecorderState {
  /** ``starting``: the microphone was asked for and has not answered; the system may be asking for permission. */
  phase: "idle" | "starting" | "recording";
  level: number;
  seconds: number;
}

const IDLE: RecorderState = { phase: "idle", level: 0, seconds: 0 };
const CLOCK_MS = 250;
/** The meter's own transition takes this long; the microphone reports several hundred times a second. */
const LEVEL_MS = 80;

export interface RecorderOptions {
  /** A recording is over, whatever ended it. Called also after the page was left. */
  onRecording: (recording: Recording) => void;
  onError: (error: unknown) => void;
  maxSeconds?: number;
}

/**
 * One recording from the microphone (SND-01). The microphone is open only in the ``recording`` phase: a second start is
 * ignored, and an answer that comes after ``stop`` or ``leave`` is closed as it arrives.
 */
export function createRecorder(options: RecorderOptions) {
  const store = voiceStore<RecorderState>(IDLE);
  let asked: AbortController | null = null;
  let capture: MicCapture | null = null;
  let clock: ReturnType<typeof setInterval> | null = null;
  let place: string | null | undefined;
  let release = () => {}; // gives the microphone free for another recorder
  let levelAt = 0;

  const toIdle = () => {
    if (clock !== null) clearInterval(clock);
    clock = null;
    asked = null;
    capture = null;
    release();
    store.set(IDLE);
    keepPage("recording", false);
  };

  const end = async (why: RecordingEnd) => {
    const running = capture;
    if (!running) {
      asked?.abort();
      if (asked) toIdle();
      return;
    }
    toIdle();
    const startedIn = place;
    const blob = await running.stop();
    options.onRecording({ blob, seconds: wavSeconds(blob.size), end: why, startedIn });
  };

  const start = async (startedIn?: string | null) => {
    if (store.get().phase !== "idle" || callIsOpen()) return;
    place = startedIn;
    const mine = new AbortController();
    release = claimMicrophone(() => void end("left"));
    asked = mine;
    store.set({ ...IDLE, phase: "starting" });
    try {
      const opened = await startMicCapture({
        signal: mine.signal,
        maxSeconds: options.maxSeconds,
        onLimit: () => void end("limit"),
        onLevel: (level) => {
          if (mine.signal.aborted || Date.now() - levelAt < LEVEL_MS) return;
          levelAt = Date.now();
          store.set((now) => (now.phase === "recording" ? { ...now, level } : now));
        },
      });
      if (mine.signal.aborted) {
        opened.cancel();
        return;
      }
      capture = opened;
      keepPage("recording", true);
      const since = Date.now();
      store.set({ ...IDLE, phase: "recording" });
      clock = setInterval(() => store.set((now) => ({ ...now, seconds: (Date.now() - since) / 1000 })), CLOCK_MS);
    } catch (err) {
      if (mine.signal.aborted) return;
      toIdle();
      options.onError(err);
    }
  };

  return {
    store,
    start,
    /** End the recording and hand it over; before the microphone has answered, give it up. */
    stop: () => end("stop"),
    /** What shows the recording is gone: as ``stop``. */
    leave: () => end("left"),
    /** End it and drop what was said. */
    cancel: () => {
      const running = capture;
      asked?.abort();
      toIdle();
      running?.cancel();
    },
  };
}

export type Recorder = ReturnType<typeof createRecorder>;

/** A recorder for as long as this part of the page is there; leaving ends its recording and hands it over. */
export function useRecorder(options: RecorderOptions): Recorder {
  const latest = useRef(options);
  latest.current = options;
  const [recorder] = useState(() =>
    createRecorder({
      maxSeconds: options.maxSeconds,
      onRecording: (recording) => latest.current.onRecording(recording),
      onError: (error) => latest.current.onError(error),
    }),
  );
  useEffect(() => () => void recorder.leave(), [recorder]);
  return recorder;
}
