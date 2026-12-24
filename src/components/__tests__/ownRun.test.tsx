import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GenerationProgressSnapshot } from "../../types";
import { ownRunView } from "../../hooks/useOwnRunProgress";
import { beginOwnRun, endOwnRun, ownRunIds } from "../../utils/ownRun";
import { foundRun } from "../RunningElsewhere";

// IMG-02, IMG-04, IMG-14: which run on the backend is the person's own, with a backend that names the run and one that does not.
const START = 1_800_000_000;
const snapshot = (over: Partial<GenerationProgressSnapshot> = {}) => ({
  active: true, phase: "diffusing", message: "", step: 3, totalSteps: 20, startedAt: START, elapsedSeconds: 5, runLabel: null,
  ...over,
} as unknown as GenerationProgressSnapshot);
const waiting = { waiting: true, position: 2, agentAhead: false };

describe("the id of a run started here", () => {
  let kept: Map<string, string>;
  beforeEach(() => {
    kept = new Map();
    vi.stubGlobal("window", {
      localStorage: {
        getItem: (key: string) => kept.get(key) ?? null,
        setItem: (key: string, value: string) => void kept.set(key, value),
        removeItem: (key: string) => void kept.delete(key),
      },
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("is kept until that run ends, beside those of another window or of a run started since", () => {
    const first = beginOwnRun("image");
    expect(first).toMatch(/^[0-9a-f]{32}$/);
    expect(ownRunIds("image")).toEqual([first]);
    expect(ownRunIds("video")).toEqual([]);
    const second = beginOwnRun("image");
    expect(ownRunIds("image")).toEqual([first, second]);
    endOwnRun("image", first);
    expect(ownRunIds("image")).toEqual([second]);
    endOwnRun("image", second);
    expect(ownRunIds("image")).toEqual([]);
    expect(kept.size).toBe(0);
  });

  it("does not pile up when no page saw the end, and survives what it cannot read", () => {
    const ids = Array.from({ length: 7 }, () => beginOwnRun("image"));
    expect(ownRunIds("image")).toEqual(ids.slice(2));
    kept.set("chaosengine.imageRun.v1", "not json");
    expect(ownRunIds("image")).toEqual([]);
    expect(ownRunIds("image")).not.toContain(beginOwnRun("video"));
  });

  it("works where the page may not keep anything", () => {
    vi.stubGlobal("window", { get localStorage(): Storage { throw new Error("denied"); } });
    expect(beginOwnRun("video")).toMatch(/^[0-9a-f]{32}$/);
    expect(ownRunIds("video")).toEqual([]);
    expect(() => endOwnRun("video", "x")).not.toThrow();
  });
});

describe("what a run's own dialog shows", () => {
  const asked = START * 1000 - 300;

  it("only its place in the queue while it waits, though another job is at work", () => {
    const other = snapshot({ startedAt: START - 60, queue: waiting });
    const { view, running } = ownRunView(other, asked, "mine", false);
    expect(running).toBe(false);
    expect(view).toMatchObject({ active: false, queue: waiting });
    // The same when the job at work began after this one was asked for: it was ahead in the queue.
    expect(ownRunView(snapshot({ queue: waiting }), asked, "mine", false).view).toMatchObject({ active: false });
  });

  it("nothing of a job that began before it, and its own steps from its start on", () => {
    expect(ownRunView(snapshot({ startedAt: START - 60 }), asked, "mine", false).view).toBeNull();
    expect(ownRunView(snapshot(), asked, "mine", false)).toMatchObject({ running: true, view: { active: true, step: 3 } });
    // Another window's request waits behind this run: this one goes on showing its steps.
    expect(ownRunView(snapshot({ queue: waiting }), asked, "mine", true).view).toMatchObject({ active: true, queue: undefined });
  });

  it("goes by the run's name where the backend gives one", () => {
    expect(ownRunView(snapshot({ startedAt: START - 60, runId: "mine" }), asked, "mine", false).view).toMatchObject({ active: true });
    expect(ownRunView(snapshot({ runId: "other" }), asked, "mine", true).view).toBeNull();
    expect(ownRunView(snapshot({ runId: null }), asked, "mine", false).view).toBeNull(); // a film's or an agent's, started since
    expect(ownRunView(null, asked, "mine", true).view).toBeNull();
    expect(ownRunView(snapshot(), null, "mine", false).view).toBeNull();
  });
});

describe("whose run a page has found", () => {
  const own = { whose: "own", id: "mine" };
  const queued = { whose: "waiting", id: "mine" };
  const other = { whose: "other", id: null };
  it("the person's own, their waiting one, or another's", () => {
    expect(foundRun(null, ["mine"])).toBeNull();
    expect(foundRun(snapshot({ runId: "mine" }), ["mine"])).toEqual(own);
    expect(foundRun(snapshot({ runId: "mine", queue: waiting }), ["mine"])).toEqual(own);
    expect(foundRun(snapshot({ runId: "film", queue: waiting }), ["mine"])).toEqual(queued);
    expect(foundRun(snapshot({ active: false, queue: waiting }), ["mine"])).toEqual(queued);
    expect(foundRun(snapshot({ active: false, queue: { ...waiting, runId: "mine" } }), ["mine"])).toEqual(queued);
    expect(foundRun(snapshot({ active: false, queue: { ...waiting, runId: "another browser" } }), ["mine"])).toBeNull();
    expect(foundRun(snapshot({ runId: null }), ["mine"])).toEqual(other); // a film's or an agent's has no page's name
    expect(foundRun(snapshot(), [])).toEqual(other);
    expect(foundRun(snapshot({ active: false, queue: waiting }), [])).toBeNull();
    // A backend that names no run: Cancel finds out.
    expect(foundRun(snapshot(), ["mine"])).toEqual(own);
  });

  it("the one at work, though another was started here since", () => {
    expect(foundRun(snapshot({ runId: "mine", queue: { ...waiting, runId: "later" } }), ["mine", "later"])).toEqual(own);
    expect(foundRun(snapshot({ runId: null, queue: { ...waiting, runId: "mine" } }), ["mine", "later"])).toEqual(queued);
    expect(foundRun(snapshot(), ["earlier", "mine"])).toEqual(own);
  });
});
