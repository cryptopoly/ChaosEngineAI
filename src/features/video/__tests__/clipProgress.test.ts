import { describe, expect, it } from "vitest";
import i18next from "i18next";
import { formatDuration } from "../../../components/RunEstimateStrip";
import { initI18n } from "../../../i18n";
import type { GenerationProgressSnapshot } from "../../../types";
import { clipProgressLine, markStep, stepSecondsLeft, timeLeftText, type StepMarks } from "../clipProgress";

const t = (_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{count, plural[^]*\}\}/, `${options.count} frames`).replace(/\{(\w+)\}/g, (_, name) => String(options[name]));

const START = 1000;
/** A run of 30 steps, `elapsed` seconds in, whose step `step` was reported `at` seconds in. */
const seen = (step: number, at: number, elapsed = at, over: Partial<GenerationProgressSnapshot> = {}) => ({
  active: true, phase: "diffusing", message: "", step, totalSteps: 30, startedAt: START, updatedAt: START + at, elapsedSeconds: elapsed, ...over,
}) as GenerationProgressSnapshot;
const marksOf = (...reads: GenerationProgressSnapshot[]) => reads.reduce<StepMarks>(markStep, []);

describe("the time left of a clip (VID-19)", () => {
  it("is known from the second step on, from the pace of the finished steps", () => {
    const first = seen(1, 40);
    expect(stepSecondsLeft(marksOf(first), first)).toBeNull();
    const second = seen(2, 50);
    expect(stepSecondsLeft(marksOf(first, second), second)).toBe(280);
    const later = seen(2, 50, 54); // the same step, four seconds on
    expect(stepSecondsLeft(marksOf(first, second, later), later)).toBe(276);
    const stuck = seen(2, 50, 500);
    expect(stepSecondsLeft(marksOf(first, second, stuck), stuck)).toBe(270);
  });

  it("starts anew with the next take, and ends with the last step", () => {
    const next = seen(1, 400);
    expect(marksOf(seen(28, 360), seen(29, 370), next)).toHaveLength(1);
    const last = seen(30, 380);
    expect(stepSecondsLeft(marksOf(seen(29, 370), last), last)).toBeNull();
    expect(marksOf(seen(29, 370), seen(30, 380), seen(0, 390, 390, { phase: "decoding" }))).toEqual([]);
  });

  it("is said to the minute, in hours past 90 minutes, and as one take's time where there are several", () => {
    expect(timeLeftText(t, 283, "Denoising")).toBe("about 5 min left");
    expect(timeLeftText(t, 23, undefined)).toBe("about 25 s left");
    expect(timeLeftText(t, 283, "Take 2 of 3: Denoising against the vocal")).toBe("about 5 min left in take 2 of 3");
    expect(formatDuration(t, 90 * 60)).toBe("90 min");
    expect(formatDuration(t, 7325)).toBe("2 h 2 min");
    expect(formatDuration(t, 7200)).toBe("2 h");
  });
});

describe("the line under Generate while a clip is made (VID-16)", () => {
  it("names the phase, and the step with its time left", () => {
    expect(clipProgressLine(t, seen(3, 60), 97, "about 5 min left")).toBe("Diffusing 97 frames · step 3 of 30 · about 5 min left");
    expect(clipProgressLine(t, seen(0, 5, 5, { phase: "loading" }), 97, null)).toBe("Loading model into memory");
    expect(clipProgressLine(t, seen(0, 5, 5, { active: false }), 97, null)).toBeNull();
    const waiting = seen(0, 0, 0, { active: false, queue: { waiting: true, position: 2, agentAhead: false } });
    expect(clipProgressLine(t, waiting, 97, null)).toBe("Waiting for another job to finish (position 2)");
  });

  // The page asks with the studio t, so a key that is only in another namespace would come out in English.
  it("is in the app's language for every phase and while it waits", async () => {
    await initI18n({ forceLocale: "de" });
    const german = i18next.getFixedT("de", "studio") as unknown as typeof t;
    const line = (over: Partial<GenerationProgressSnapshot>, step = 0) => clipProgressLine(german, seen(step, 60, 60, over), 97, null);
    const waiting = (agentAhead: boolean) => line({ active: false, queue: { waiting: true, position: 2, agentAhead } });
    expect(waiting(false)).toBe("Warten, bis ein anderer Auftrag fertig ist (Position 2)");
    expect(waiting(true)).toBe("Warten, bis ein Agent-Auftrag fertig ist");
    const said = (["loading", "encoding", "diffusing", "decoding", "saving"] as const).map((phase) => [
      line({ phase }, 3), clipProgressLine(t, seen(3, 60, 60, { phase }), 97, null),
    ]);
    for (const [ours, english] of said) expect(ours).not.toBe(english);
  });
});
