import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GenerationProgressSnapshot } from "../../types";
import { ownRunView } from "../../hooks/useOwnRunProgress";
import { beginOwnRun, endOwnRun, ownRunId } from "../../utils/ownRun";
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

  it("is kept until that run ends, and a later one of another window stays", () => {
    const first = beginOwnRun("image");
    expect(first).toMatch(/^[0-9a-f]{32}$/);
    expect(ownRunId("image")).toBe(first);
    expect(ownRunId("video")).toBeNull();
    const second = beginOwnRun("image");
    expect(second).not.toBe(first);
    endOwnRun("image", first);
    expect(ownRunId("image")).toBe(second);
    endOwnRun("image", second);
    expect(ownRunId("image")).toBeNull();
  });

  it("works where the page may not keep anything", () => {
    vi.stubGlobal("window", { get localStorage(): Storage { throw new Error("denied"); } });
    expect(beginOwnRun("video")).toMatch(/^[0-9a-f]{32}$/);
    expect(ownRunId("video")).toBeNull();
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
  it("the person's own, their waiting one, or another's", () => {
    expect(foundRun(null, "mine")).toBeNull();
    expect(foundRun(snapshot({ runId: "mine" }), "mine")).toBe("own");
    expect(foundRun(snapshot({ runId: "mine", queue: waiting }), "mine")).toBe("own");
    expect(foundRun(snapshot({ runId: "film", queue: waiting }), "mine")).toBe("waiting");
    expect(foundRun(snapshot({ active: false, queue: waiting }), "mine")).toBe("waiting");
    expect(foundRun(snapshot({ active: false, queue: { ...waiting, runId: "mine" } }), "mine")).toBe("waiting");
    expect(foundRun(snapshot({ active: false, queue: { ...waiting, runId: "another window" } }), "mine")).toBeNull();
    expect(foundRun(snapshot({ runId: null }), "mine")).toBe("other"); // a film's or an agent's has no page's name
    expect(foundRun(snapshot(), null)).toBe("other");
    expect(foundRun(snapshot({ active: false, queue: waiting }), null)).toBeNull();
    // A backend that names no run: Cancel finds out.
    expect(foundRun(snapshot(), "mine")).toBe("own");
  });
});
