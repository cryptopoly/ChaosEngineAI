/** Starting a second run right after the first (FE-19): it is sent at the revision the first start left, as the backend
 * asks, and it shows as waiting its turn, however long the first answer takes. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), startStoryboardBatch: vi.fn(), getStoryboardBatch: vi.fn() }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));

import { StoryboardRevisionConflict } from "../../../api/storyboard";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

type Run = { id: string; state: string; results: unknown[] };
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

/** Records a start at once, as the backend does, and answers it after `answerMs`. A start at an old revision is refused. */
function backend(answerMs: number[], runs: Run[] = []) {
  let revision = 5;
  const payload = () => ({ project: { id: "p1", name: "Film", revision, batches: [...runs], shots: [] }, timeline: { total: 0 }, guide: null });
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
afterEach(() => void vi.useRealTimers());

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
