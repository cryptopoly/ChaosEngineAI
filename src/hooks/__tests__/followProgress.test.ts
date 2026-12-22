import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GenerationProgressSnapshot } from "../../types";
import runningElsewhere from "../../components/RunningElsewhere.tsx?raw";
import { followProgress } from "../useGenerationProgress";

// PF-11: Image and Video Studio asked for progress every 2 s in a hidden window, for a run nobody was waiting for.
type FakeDocument = EventTarget & { visibilityState: DocumentVisibilityState };

const SNAPSHOT = { active: true, phase: "diffusing", step: 3, totalSteps: 20 } as unknown as GenerationProgressSnapshot;

describe("followProgress", () => {
  let doc: FakeDocument;
  const show = (state: DocumentVisibilityState) => {
    doc.visibilityState = state;
    doc.dispatchEvent(new Event("visibilitychange"));
  };
  beforeEach(() => {
    vi.useFakeTimers();
    doc = Object.assign(new EventTarget(), { visibilityState: "visible" as DocumentVisibilityState });
    vi.stubGlobal("document", doc);
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("a screen that only watches rests while the window is hidden and looks at once when it shows again", async () => {
    const read = vi.fn(async () => SNAPSHOT);
    const onSnapshot = vi.fn();
    const stop = followProgress({ read, onSnapshot, intervalMs: 2000, restWhileHidden: true });
    await vi.advanceTimersByTimeAsync(4000);
    expect(read).toHaveBeenCalledTimes(3); // at once, then every 2 s
    expect(onSnapshot).toHaveBeenLastCalledWith(SNAPSHOT);
    show("hidden");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(3);
    show("visible");
    await vi.advanceTimersByTimeAsync(0);
    expect(read).toHaveBeenCalledTimes(4);
    await vi.advanceTimersByTimeAsync(2000);
    expect(read).toHaveBeenCalledTimes(5);
    stop();
  });

  it("hiding and showing within one interval starts no second loop", async () => {
    const read = vi.fn(async () => SNAPSHOT);
    const stop = followProgress({ read, onSnapshot: vi.fn(), intervalMs: 2000, restWhileHidden: true });
    await vi.advanceTimersByTimeAsync(500);
    show("hidden");
    show("visible");
    show("visible");
    await vi.advanceTimersByTimeAsync(1500);
    expect(read).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(2000);
    expect(read).toHaveBeenCalledTimes(3);
    stop();
  });

  it("asks nothing when it starts in a hidden window, until that shows", async () => {
    show("hidden");
    const read = vi.fn(async () => SNAPSHOT);
    const stop = followProgress({ read, onSnapshot: vi.fn(), intervalMs: 2000, restWhileHidden: true });
    await vi.advanceTimersByTimeAsync(10_000);
    expect(read).not.toHaveBeenCalled();
    show("visible");
    expect(read).toHaveBeenCalledTimes(1);
    stop();
  });

  it("the person's own run is followed hidden or not", async () => {
    show("hidden");
    const read = vi.fn(async () => SNAPSHOT);
    const stop = followProgress({ read, onSnapshot: vi.fn(), intervalMs: 500, restWhileHidden: false });
    await vi.advanceTimersByTimeAsync(2000);
    expect(read).toHaveBeenCalledTimes(5);
    stop();
  });

  it("keeps the last snapshot through a failed read, and goes on", async () => {
    const read = vi.fn<() => Promise<GenerationProgressSnapshot>>().mockResolvedValueOnce(SNAPSHOT).mockRejectedValueOnce(new Error("busy")).mockResolvedValue(SNAPSHOT);
    const onSnapshot = vi.fn();
    const stop = followProgress({ read, onSnapshot, intervalMs: 500, restWhileHidden: false });
    await vi.advanceTimersByTimeAsync(1000);
    expect(read).toHaveBeenCalledTimes(3);
    expect(onSnapshot).toHaveBeenCalledTimes(2);
    stop();
  });

  it("stopped while a request is out, it neither reports the answer nor asks again", async () => {
    let answer: (value: GenerationProgressSnapshot) => void = () => undefined;
    const read = vi.fn(() => new Promise<GenerationProgressSnapshot>((resolve) => { answer = resolve; }));
    const onSnapshot = vi.fn();
    const stop = followProgress({ read, onSnapshot, intervalMs: 2000, restWhileHidden: true });
    stop();
    answer(SNAPSHOT);
    await vi.advanceTimersByTimeAsync(10_000);
    show("hidden");
    show("visible");
    await vi.advanceTimersByTimeAsync(10_000);
    expect(onSnapshot).not.toHaveBeenCalled();
    expect(read).toHaveBeenCalledTimes(1);
  });

  it("the Studios watch with an interval of their own, which is what rests", () => {
    expect(runningElsewhere).toContain("useGenerationProgress(kind, !ownRunActive, WATCH_INTERVAL_MS)");
  });
});
