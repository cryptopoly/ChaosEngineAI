/**
 * Several runs started quickly while the run in front keeps saving what it makes, on a computer that answers slowly
 * (QA 2 E): every start lands, or says why it did not. The hook is mounted without a DOM; the backend is a stand-in.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const server = vi.hoisted(() => ({ revision: 1, started: [] as string[], refuse: null as string | null, asked: 0, state: "queued" }));
const ANSWER_MS = 1_500;
vi.mock("../../../api", async (original) => {
  const real = await original<typeof import("../../../api")>();
  const project = () => ({ id: "p", name: `as of ${server.revision}`, revision: server.revision, defaults: {}, shots: [], batches: [] });
  return {
    ...real,
    getStoryboardProject: async () => ({ project: project(), timeline: { total: 0, shots: [] } }),
    getStoryboardBatch: async () => ({ batch: { id: "b", state: server.state === "running" ? "running" : "done", results: [] }, revision: server.revision }),
    startStoryboardBatch: async (_id: string, options: { revision?: number | null; shotIds: string[] }) => {
      server.asked += 1;
      await new Promise((resolve) => setTimeout(resolve, ANSWER_MS / 2));
      server.revision += 1; // the run in front saved a picture while this was on its way
      const stale = options.revision != null && options.revision !== server.revision;
      const answer = project();
      if (!stale && !server.refuse) server.started.push(options.shotIds[0]);
      await new Promise((resolve) => setTimeout(resolve, ANSWER_MS / 2));
      if (stale) throw new real.StoryboardRevisionConflict("The project changed.", answer as never);
      if (server.refuse) throw new real.StoryboardApiError(server.refuse, 400);
      return { batch: { id: `b-${options.shotIds[0]}`, state: server.state, results: [] }, revision: server.revision, batchId: "b" };
    },
  };
});

import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

beforeEach(() => {
  vi.useFakeTimers();
  Object.assign(server, { revision: 1, started: [], refuse: null, asked: 0, state: "queued" });
});
afterEach(() => vi.useRealTimers());

async function open() {
  const m = mountHook(() => useStoryboard(true, "p"));
  await vi.advanceTimersByTimeAsync(10);
  expect(m.now.project?.id).toBe("p");
  return m;
}

describe("starting runs while another one saves", () => {
  it("every one of five quick starts lands, in order, with slow answers", async () => {
    const m = await open();
    const shots = ["a", "b", "c", "d", "e"];
    const landed = Promise.all(shots.map((id) => m.now.startBatch("more-stills", [id])));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(await landed).toEqual([true, true, true, true, true]);
    expect(server.started).toEqual(shots);
    expect([m.now.notice, m.now.error]).toEqual([null, null]);
    m.unmount();
  });

  it("a start that landed on the second ask reads the project again: it was made for what another one had saved", async () => {
    const m = await open();
    server.state = "running"; // one that waits its turn has the project read in any case
    const landed = m.now.startBatch("still", ["a"]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(await landed).toBe(true);
    expect(m.now.project?.name).toBe(`as of ${server.revision}`);
    m.unmount();
  });

  it("a start the backend refuses says why and is not asked again", async () => {
    const m = await open();
    server.refuse = "Shot 2 is locked.";
    const landed = m.now.startBatch("still", ["b"]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(await landed).toBe(false);
    expect([m.now.error, server.asked]).toEqual(["Shot 2 is locked.", 2]); // once stale, once refused
    m.unmount();
  });
});
