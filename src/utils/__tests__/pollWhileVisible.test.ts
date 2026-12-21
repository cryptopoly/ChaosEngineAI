import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { pollWhileVisible } from "../pollWhileVisible";
import { watchFinishedJobs } from "../../hooks/useRefreshWhileOpen";
import app from "../../App.tsx?raw";
import storyboardProjects from "../../features/storyboard/useStoryboardProjects.ts?raw";

// D0277: background polling rests while the window is hidden and looks at once when it shows again.
type FakeDocument = EventTarget & { visibilityState: DocumentVisibilityState };

function fakeDocument(state: DocumentVisibilityState): FakeDocument {
  return Object.assign(new EventTarget(), { visibilityState: state });
}

function setVisibility(doc: FakeDocument, state: DocumentVisibilityState) {
  doc.visibilityState = state;
  doc.dispatchEvent(new Event("visibilitychange"));
}

describe("pollWhileVisible", () => {
  let doc: FakeDocument;
  beforeEach(() => {
    vi.useFakeTimers();
    doc = fakeDocument("visible");
    vi.stubGlobal("document", doc);
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("polls on its timer while the window is visible", () => {
    const tick = vi.fn();
    const stop = pollWhileVisible(tick, 1000);
    expect(tick).not.toHaveBeenCalled();
    vi.advanceTimersByTime(3000);
    expect(tick).toHaveBeenCalledTimes(3);
    stop();
  });

  it("rests while hidden, then ticks at once on showing and keeps its timer", () => {
    const tick = vi.fn();
    const stop = pollWhileVisible(tick, 1000);
    vi.advanceTimersByTime(1000);
    expect(tick).toHaveBeenCalledTimes(1);
    setVisibility(doc, "hidden");
    vi.advanceTimersByTime(60_000);
    expect(tick).toHaveBeenCalledTimes(1);
    setVisibility(doc, "visible");
    expect(tick).toHaveBeenCalledTimes(2); // at once
    vi.advanceTimersByTime(1000);
    expect(tick).toHaveBeenCalledTimes(3);
    // A second "visible" event while already polling neither ticks nor starts a second timer.
    setVisibility(doc, "visible");
    vi.advanceTimersByTime(1000);
    expect(tick).toHaveBeenCalledTimes(4);
    stop();
  });

  it("starts resting when the window is already hidden", () => {
    setVisibility(doc, "hidden");
    const tick = vi.fn();
    const stop = pollWhileVisible(tick, 1000);
    vi.advanceTimersByTime(5000);
    expect(tick).not.toHaveBeenCalled();
    setVisibility(doc, "visible");
    expect(tick).toHaveBeenCalledTimes(1);
    stop();
  });

  it("stops for good, hidden or shown, once stopped", () => {
    const tick = vi.fn();
    const stop = pollWhileVisible(tick, 1000);
    stop();
    vi.advanceTimersByTime(5000);
    setVisibility(doc, "hidden");
    setVisibility(doc, "visible");
    vi.advanceTimersByTime(5000);
    expect(tick).not.toHaveBeenCalled();
  });

  it("an open library does not ask for finished jobs while hidden, and catches up on showing", async () => {
    let finished = 1;
    const refresh = vi.fn(async () => undefined);
    const readFinished = vi.fn(async () => finished);
    const stop = watchFinishedJobs({ refresh, onOpen: false, readFinished, intervalMs: 1000 });
    await vi.advanceTimersByTimeAsync(1000);
    const reads = readFinished.mock.calls.length;
    setVisibility(doc, "hidden");
    finished = 2;
    await vi.advanceTimersByTimeAsync(30_000);
    expect(readFinished).toHaveBeenCalledTimes(reads);
    expect(refresh).not.toHaveBeenCalled();
    setVisibility(doc, "visible");
    await vi.advanceTimersByTimeAsync(0);
    expect(refresh).toHaveBeenCalledTimes(1);
    stop();
  });

  it("is used by the main backend poll and the projects list", () => {
    expect(app).toContain("return pollWhileVisible(() => {");
    expect(storyboardProjects).toContain("return pollWhileVisible(() => void refresh(), LIST_REFRESH_MS);");
  });
});
