/** Starting a second run right after the first (FE-19): it is sent at the revision the first start left, as the backend
 * asks, and it shows as waiting its turn, however long the first answer takes. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), startStoryboardBatch: vi.fn(), getStoryboardBatch: vi.fn() }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));

import { StoryboardApiError, StoryboardRevisionConflict } from "../../../api/storyboard";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

type Run = { id: string; state: string; results: unknown[] };
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

/** Records a start at once, as the backend does, and answers it after `answerMs`. A start at an old revision is refused. */
function backend(answerMs: number[], runs: Run[] = []) {
  let revision = 5;
  const payload = () => ({ project: { id: "p1", name: "Film", revision, batches: [...runs], defaults: {}, shots: [] }, timeline: { total: 0 }, guide: null });
  api.getStoryboardProject.mockImplementation(async () => payload());
  api.getStoryboardBatch.mockImplementation(async (_id: string, batchId: string) => ({ batch: runs.find((r) => r.id === batchId), revision, progress: null }));
  api.startStoryboardBatch.mockImplementation(async (_id: string, body: { revision: number }) => {
    const late = answerMs.shift() ?? 0;
    if (body.revision !== revision) throw new StoryboardRevisionConflict("changed", payload().project as never);
    const made = { id: `b${runs.length + 1}`, state: runs.length > 0 ? "queued" : "running", results: [] };
    runs.push(made);
    const answer = { batch: made, batchId: made.id, revision: ++revision };
    await wait(late);
    return answer;
  });
}

beforeEach(() => void vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.clearAllMocks();
});

describe("a second run started before the first start is answered", () => {
  it("is started too, and waits its turn behind the first", async () => {
    backend([800, 10]);
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    const starts = [hook.now.startBatch("still", ["s1"]), hook.now.startBatch("clip", ["s2"])];
    await vi.advanceTimersByTimeAsync(900);
    expect(await Promise.all(starts)).toEqual([true, true]);
    expect(hook.now.notice).toBeNull();
    expect(hook.now.batch?.id).toBe("b1");
    expect(hook.now.waitingRuns?.map((run) => run.id)).toEqual(["b2"]);
    hook.unmount();
  });
});

describe("a run that waits behind one this page does not show", () => {
  it("reads the project again, and follows the one that runs", async () => {
    const runs: Run[] = [];
    backend([10], runs);
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    runs.push({ id: "b1", state: "running", results: [] }); // started elsewhere, after this page read the project
    const start = hook.now.startBatch("clip", ["s2"]);
    await vi.advanceTimersByTimeAsync(100);
    expect(await start).toBe(true);
    expect(hook.now.batch?.id).toBe("b1");
    expect(hook.now.waitingRuns?.map((run) => run.id)).toEqual(["b2"]);
    hook.unmount();
  });
});

describe("starts while the run in front of them saves what it makes", () => {
  it("are all asked again, and none is dropped", async () => {
    const runs: Run[] = [];
    backend([150, 150, 150, 150], runs);
    let revision = 5;
    let conflicts = 0;
    api.getStoryboardProject.mockImplementation(async () =>
      ({ project: { id: "p1", name: "Film", revision, batches: [...runs], defaults: {}, shots: [] }, timeline: { total: 0 }, guide: null }));
    api.startStoryboardBatch.mockImplementation(async (_id: string, body: { revision: number | null }) => {
      await wait(150); // a slow backend: the run saves while the request is on its way
      if (body.revision !== null && body.revision !== revision) { // asked again without one, it is started as things are
        conflicts += 1;
        throw new StoryboardRevisionConflict("changed", { id: "p1", name: "Film", revision, batches: [...runs], defaults: {}, shots: [] } as never);
      }
      const made = { id: `b${runs.length + 1}`, state: runs.length > 0 ? "queued" : "running", results: [] };
      runs.push(made);
      return { batch: made, batchId: made.id, revision: ++revision };
    });
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    const starts = [1, 2, 3, 4].map((n) => hook.now.startBatch("still", [`s${n}`]));
    for (const at of [200, 330, 500, 700]) setTimeout(() => (revision += 1), at);
    await vi.advanceTimersByTimeAsync(3000);
    expect(await Promise.all(starts)).toEqual([true, true, true, true]);
    expect(conflicts).toBeGreaterThan(1);
    expect(hook.now.notice).toBeNull();
    expect(hook.now.error).toBeNull();
    expect(hook.now.batch?.id).toBe("b1");
    expect(hook.now.waitingRuns?.map((run) => run.id)).toEqual(["b2", "b3", "b4"]);
    hook.unmount();
  });

  it("a start that is not possible any more says so, also while the others go on", async () => {
    const runs: Run[] = [];
    backend([10, 10, 10], runs);
    const start = api.startStoryboardBatch.getMockImplementation() as (id: string, body: { shotIds?: string[] }) => Promise<unknown>;
    api.startStoryboardBatch.mockImplementation(async (id: string, body: { shotIds?: string[] }) => {
      if (body.shotIds?.[0] === "gone") throw new StoryboardApiError("Unknown shot ids: gone.", 400);
      return await start(id, body);
    });
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    const starts = [hook.now.startBatch("still", ["s1"]), hook.now.startBatch("still", ["gone"]), hook.now.startBatch("still", ["s3"])];
    await vi.advanceTimersByTimeAsync(10_000); // the run in front is read again and again meanwhile
    expect(await Promise.all(starts)).toEqual([true, false, true]);
    expect(hook.now.error).toBe("Unknown shot ids: gone.");
    void hook.now.startBatch("still", ["s4"]); // the next thing asked starts with no old message
    await vi.advanceTimersByTimeAsync(100);
    expect(hook.now.error).toBeNull();
    hook.unmount();
  });

  it("stops asking when the project changes every time, and says it changed elsewhere", async () => {
    backend([]);
    let revision = 5;
    api.startStoryboardBatch.mockImplementation(async () => {
      revision += 1;
      throw new StoryboardRevisionConflict("changed", { id: "p1", name: "Film", revision, batches: [], defaults: {}, shots: [] } as never);
    });
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    const start = hook.now.startBatch("still", ["s1"]);
    await vi.advanceTimersByTimeAsync(3000);
    expect(await start).toBe(false);
    expect(hook.now.notice).toBe("conflict");
    expect(api.startStoryboardBatch.mock.calls.length).toBeLessThan(20);
    hook.unmount();
  });
});
