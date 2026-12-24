import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MAX_RECORDING_SECONDS, claimMicrophoneForCall } from "../audio";
import { createRecorder, type Recording } from "../recorder";
import { fakeMic, settled } from "./fakeMic";

let mic: ReturnType<typeof fakeMic>;
let done: Recording[];
let errors: unknown[];
const recorder = (maxSeconds?: number) =>
  createRecorder({ maxSeconds, onRecording: (one) => done.push(one), onError: (error) => errors.push(error) });

beforeEach(() => {
  vi.useFakeTimers();
  mic = fakeMic();
  done = [];
  errors = [];
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the recorder of the voice pages (SND-01)", () => {
  it("shows that it waits for the microphone, then records and hands the audio over", async () => {
    const one = recorder();
    void one.start();
    expect(one.store.get().phase).toBe("starting");
    await mic.answer();
    expect(one.store.get().phase).toBe("recording");
    mic.say(2);
    vi.advanceTimersByTime(2000);
    expect(one.store.get().seconds).toBe(2);
    await one.stop();
    expect(one.store.get()).toEqual({ phase: "idle", level: 0, seconds: 0 });
    expect(done).toMatchObject([{ seconds: 2, end: "stop" }]);
    expect(mic.open).toBe(0);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("hands over where it was started, also when the next one starts elsewhere before the audio is ready", async () => {
    const chat = recorder();
    void chat.start("alpha");
    await mic.answer();
    mic.say(1);
    const ending = chat.stop();
    void chat.start("beta");
    await ending;
    expect(done).toMatchObject([{ startedIn: "alpha" }]);
    await mic.answer();
    await chat.stop();
    expect(done.map((one) => one.startedIn)).toEqual(["alpha", "beta"]);
  });

  it("ignores a second start, also before the microphone answered", async () => {
    const one = recorder();
    void one.start();
    void one.start();
    await mic.answer();
    void one.start();
    await settled();
    expect(mic.asked).toBe(1);
    await one.stop();
    expect(mic.open).toBe(0);
  });

  it("closes a microphone that answers after the button was let go, the page was left or Cancel", async () => {
    for (const end of ["stop", "leave", "cancel"] as const) {
      const one = recorder();
      void one.start();
      await one[end]();
      expect(one.store.get().phase).toBe("idle");
      await mic.answer();
      expect(mic.open, end).toBe(0);
      expect(one.store.get().phase).toBe("idle");
    }
    expect(done).toEqual([]);
    expect(errors).toEqual([]);
  });

  it("starts again while an answer that nobody waits for is still out", async () => {
    const one = recorder();
    void one.start();
    await one.stop();
    void one.start();
    await mic.answer();
    expect(mic.open).toBe(0);
    expect(one.store.get().phase).toBe("starting");
    await mic.answer();
    expect(mic.open).toBe(1);
    expect(one.store.get().phase).toBe("recording");
    one.cancel();
    expect(mic.open).toBe(0);
    expect(done).toEqual([]);
  });

  it("hands over what was said when the page is left", async () => {
    const one = recorder();
    void one.start();
    await mic.answer();
    mic.say(4);
    await one.leave();
    expect(mic.open).toBe(0);
    expect(done).toMatchObject([{ seconds: 4, end: "left" }]);
  });

  it("ends by itself at the limit, 15 minutes unless told less", async () => {
    for (const [one, limit] of [[recorder(), MAX_RECORDING_SECONDS], [recorder(30), 30]] as const) {
      done = [];
      void one.start();
      await mic.answer();
      mic.say(limit - 1);
      expect(done).toEqual([]);
      mic.say(5);
      await settled();
      expect(done).toMatchObject([{ seconds: limit, end: "limit" }]);
      expect(mic.open).toBe(0);
    }
  });

  it("says why there is no microphone, and closes one that opened but cannot be used", async () => {
    const one = recorder();
    void one.start();
    await mic.refuse(new DOMException("no", "NotAllowedError"));
    expect(one.store.get().phase).toBe("idle");
    expect(errors).toHaveLength(1);
    vi.stubGlobal("AudioContext", class {
      constructor() {
        throw new Error("no audio here");
      }
    });
    void one.start();
    await mic.answer();
    expect(mic.open).toBe(0);
    expect(one.store.get().phase).toBe("idle");
    expect(errors).toHaveLength(2);
  });

  it("lets only one recording run, and none behind a voice call", async () => {
    const [chat, transcribe] = [recorder(), recorder()];
    void chat.start();
    await mic.answer();
    mic.say(1);
    void transcribe.start();
    await mic.answer();
    expect(done).toMatchObject([{ seconds: 1, end: "left" }]);
    expect(mic.open).toBe(1);
    mic.say(3);
    const callOver = claimMicrophoneForCall();
    await settled();
    expect(done).toMatchObject([{ seconds: 1 }, { seconds: 3, end: "left" }]);
    expect(mic.open).toBe(0);
    void chat.start();
    expect(chat.store.get().phase).toBe("idle");
    callOver();
    callOver();
    void chat.start();
    expect(chat.store.get().phase).toBe("starting");
    chat.cancel();
  });
});
