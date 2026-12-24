import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ speakVoice: vi.fn(), cancelSpeak: vi.fn(), saveSpeech: vi.fn() }));
vi.mock("../../../../api/voice", async (original) => ({ ...(await original<object>()), ...api }));

import type { SpeakBody } from "../../../../types";
import { settled } from "../../__tests__/fakeMic";
import { encodeWav, wavSeconds } from "../../audio";
import { splitSpeech } from "../../studio/speech";
import {
  cancelSpeakRun, continueSpeak, dropFinishedParts, partsToGoOn, runSeed, saveFinishedParts, speakClips, speakMessage, speakRun, startSpeak, type SpeakPlan,
} from "../speakRun";

const TEXT = "First part.\n\nSecond part.\n\nThird part.";
const plan = (text = TEXT): SpeakPlan => ({
  parts: splitSpeech(text), text, voiceName: "A calm voice", voiceKind: "design",
  body: { voice: "design", style: "A calm voice", speed: 1, pitch: 0, seed: 7 },
});

/** A second of speech, as the backend answers it. */
let wav: string;
let requests: Array<{ body: SpeakBody; resolve: (over?: object) => Promise<void>; reject: (error: unknown) => Promise<void> }>;
const status = () => {
  const run = speakRun.get();
  return run && `${run.running ? "running" : "stopped"} ${run.done.length}/${run.plan.parts.length}`;
};

beforeEach(async () => {
  vi.stubGlobal("window", { addEventListener: () => {}, removeEventListener: () => {} });
  wav = btoa(String.fromCharCode(...new Uint8Array(await encodeWav(new Float32Array(16_000)).arrayBuffer())));
  requests = [];
  api.speakVoice.mockImplementation((body: SpeakBody, signal: AbortSignal) =>
    new Promise((resolve, reject) => {
      requests.push({
        body,
        resolve: async (over = {}) => {
          resolve({ audio: wav, durationS: 1, chunks: 1, voice: body.voice, kind: "design", model: "m", modelName: "M", clonedVoice: false, libraryId: null, notes: [], ...over });
          await settled();
        },
        reject: async (error) => {
          reject(error);
          await settled();
        },
      });
      signal.addEventListener("abort", () => reject(new Error("Request cancelled")));
    }),
  );
  api.saveSpeech.mockResolvedValue({ id: "lib-1" });
});
afterEach(async () => {
  cancelSpeakRun();
  await settled();
  dropFinishedParts();
  speakClips.set([]);
  speakMessage.set({ error: null, notes: [] });
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("a long text on Speak", () => {
  it("speaks every part with the same seed and shows it on the clip (SND-06)", async () => {
    void startSpeak(plan());
    void startSpeak(plan("Another click."));
    await requests[0].resolve();
    await requests[1].resolve();
    await requests[2].resolve();
    expect(requests.map(({ body }) => [body.text, body.seed])).toEqual([["First part.", 7], ["Second part.", 7], ["Third part.", 7]]);
    expect(speakRun.get()).toBeNull();
    expect(speakClips.get()).toMatchObject([{ text: TEXT, seed: 7, libraryId: "lib-1", durationS: 4.2 }]);
  });

  it("shows the seed that the backend says it used", async () => {
    void startSpeak(plan("One."));
    await requests[0].resolve({ seed: null });
    expect(speakClips.get()[0].seed).toBeNull();
  });

  it("keeps the finished parts after a failure and goes on from the failed one (SND-05)", async () => {
    void startSpeak(plan());
    await requests[0].resolve();
    await requests[1].resolve();
    await requests[2].reject(new TypeError("Failed to fetch"));
    expect(status()).toBe("stopped 2/3");
    expect(speakRun.get()?.error?.sentence).toContain("The backend is not answering.");
    expect(speakClips.get()).toEqual([]);
    void continueSpeak(TEXT);
    expect(status()).toBe("running 2/3");
    expect(requests[3].body).toMatchObject({ text: "Third part.", seed: 7, style: "A calm voice" });
    expect(requests[3].body.runId).not.toBe(requests[0].body.runId);
    await requests[3].resolve();
    expect(speakClips.get()).toMatchObject([{ text: TEXT, durationS: 4.2 }]);
  });

  it("keeps them after Cancel, which names its own run (SND-04)", async () => {
    void startSpeak(plan());
    await requests[0].resolve();
    cancelSpeakRun();
    await settled();
    expect(api.cancelSpeak.mock.calls).toEqual([[requests[0].body.runId]]);
    expect(requests[1].body.runId).toBe(requests[0].body.runId);
    expect(status()).toBe("stopped 1/3");
    expect(speakRun.get()?.error).toBeNull();
    await saveFinishedParts();
    expect(speakRun.get()).toBeNull();
    expect(speakClips.get()).toMatchObject([{ text: "First part.", durationS: 1, libraryId: "lib-1" }]);
    expect(wavSeconds(speakClips.get()[0].blob.size)).toBe(1);
  });

  it("leaves nothing to go on with when no part was finished", async () => {
    void startSpeak(plan());
    await requests[0].reject(new Error("no"));
    expect(speakRun.get()).toBeNull();
    expect(speakMessage.get().error?.sentence).toBe("no");
    void startSpeak(plan());
    cancelSpeakRun();
    await settled();
    expect(speakRun.get()).toBeNull();
    expect(speakMessage.get().error).toBeNull();
  });

  it("does not throw finished parts away when something else is made", async () => {
    void startSpeak(plan());
    await requests[0].resolve();
    cancelSpeakRun();
    await settled();
    void startSpeak(plan("Something else."));
    expect(speakClips.get()).toMatchObject([{ text: "First part.", libraryId: null }]);
    await requests[2].resolve();
    expect(speakClips.get().map((clip) => clip.text)).toEqual(["Something else.", "First part."]);
  });

  it("goes on with a changed text only when it still begins with the finished parts", async () => {
    void startSpeak(plan());
    await requests[0].resolve();
    cancelSpeakRun();
    await settled();
    const run = speakRun.get()!;
    expect(partsToGoOn(run, "First part.\n\nA shorter end.").parts.map((part) => part.text)).toEqual(["First part.", "A shorter end."]);
    expect(partsToGoOn(run, "Changed.\n\nSecond part.")).toMatchObject({ text: TEXT });
    expect(partsToGoOn(run, "")).toMatchObject({ text: TEXT });
  });

  it("keeps the clip and says why when the Library does not take it", async () => {
    api.saveSpeech.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    void startSpeak(plan("One."));
    await requests[0].resolve();
    expect(speakClips.get()).toMatchObject([{ libraryId: null }]);
    expect(speakMessage.get().notes[0]).toContain("The clip could not be saved to the Library (The backend is not answering.");
  });
});

describe("runSeed", () => {
  it("takes the chosen seed, else draws one, and gives the quick voices none", () => {
    expect(runSeed("42", "preset")).toBe(42);
    expect(runSeed("", "builtin")).toBeNull();
    const drawn = new Set(Array.from({ length: 20 }, () => runSeed("", "design")));
    expect(drawn.size).toBeGreaterThan(1);
    for (const seed of drawn) {
      expect(seed).toBeGreaterThanOrEqual(0);
      expect(seed).toBeLessThanOrEqual(2 ** 31 - 1);
    }
  });
});
