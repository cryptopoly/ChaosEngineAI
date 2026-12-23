/** The lead's poll and the project reload it causes: an idle film is left alone, and a late reload never undoes a save. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LeadSnapshot } from "../../../api/storyboardLead";
import type { ChatMessage } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), runStoryboardOp: vi.fn(), startStoryboardBatch: vi.fn() }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));

import { useLead } from "../lead/useLead";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

/** Answers like the backend: the thread only when the caller does not say it has that many messages already. */
function leadApi(thread: () => ChatMessage[]) {
  const fetchLead = vi.fn(async (projectId: string, have?: number): Promise<LeadSnapshot> => ({
    projectId, sessionId: `lead-${projectId}`, messageCount: thread().length,
    messages: have === thread().length ? null : thread(), run: null,
    turn: { running: false, plans: [], partial: null }, resting: false, job: null, notes: [],
  }));
  return { fetchLead } as unknown as NonNullable<Parameters<typeof useLead>[3]> & { fetchLead: typeof fetchLead };
}

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("the project is reloaded only when the lead's thread moved", () => {
  it("a film nobody started a lead in is never reloaded", async () => {
    const changed = vi.fn();
    const client = leadApi(() => []);
    const hook = mountHook(() => useLead("p1", true, changed, client));
    await vi.advanceTimersByTimeAsync(60_000);
    hook.unmount();
    expect(client.fetchLead.mock.calls.length).toBeGreaterThan(4);
    expect(client.fetchLead.mock.calls[1][1]).toBe(0);
    expect(changed).not.toHaveBeenCalled();
  });

  it("a thread is read once, and a new reply reloads the project once", async () => {
    const changed = vi.fn();
    let thread = [{ role: "user", text: "a" }, { role: "assistant", text: "b" }] as ChatMessage[];
    const hook = mountHook(() => useLead("p1", true, changed, leadApi(() => thread)));
    await vi.advanceTimersByTimeAsync(30_000);
    const opened = changed.mock.calls.length;
    thread = [...thread, { role: "assistant", text: "c" } as ChatMessage];
    await vi.advanceTimersByTimeAsync(30_000);
    expect(hook.now.messages).toHaveLength(3);
    hook.unmount();
    expect(changed.mock.calls.length - opened).toBe(1);
  });
});

describe("a project read that arrives late", () => {
  const payload = (revision: number, brief: string) =>
    ({ project: { id: "p1", name: "Film", revision, batches: [], shots: [], plan: { brief } }, timeline: { total: 0 }, guide: null });
  const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

  it("does not put an older revision over a saved edit", async () => {
    let server = payload(5, "old brief");
    api.getStoryboardProject.mockImplementation(async () => {
      const read = server;
      await wait(300);
      return read;
    });
    api.runStoryboardOp.mockImplementation(async (_id: string, revision: number, _op: string, args: { brief: string }) => {
      await wait(40);
      expect(revision).toBe(server.project.revision); // a stale one is what the backend refuses
      return (server = payload(revision + 1, args.brief));
    });
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(400);
    const reload = hook.now.reload();
    const save = hook.now.op("set_plan" as never, { brief: "new brief" } as never);
    await vi.advanceTimersByTimeAsync(500);
    await Promise.all([reload, save]);
    expect(hook.now.project).toMatchObject({ revision: 6, plan: { brief: "new brief" } });
    const second = hook.now.op("set_plan" as never, { brief: "second edit" } as never);
    await vi.advanceTimersByTimeAsync(500);
    expect(await second).toBe(true);
    expect(hook.now.notice).toBeNull();
    hook.unmount();
  });
});

describe("Run anyway for the film's too large model", () => {
  it("goes with every run started here, for that model at that size and length only", async () => {
    let defaults: Record<string, string | number | null> = { imageModel: "big", videoModel: null, width: 1280, height: 720 };
    let shots = [{ seconds: 4 }, { seconds: 6 }];
    let revision = 1;
    const read = () => ({ project: { id: "p1", name: "Film", revision, batches: [], shots, defaults }, timeline: { total: 0 }, guide: null });
    api.getStoryboardProject.mockImplementation(async () => read());
    api.runStoryboardOp.mockImplementation(async () => {
      revision += 1;
      defaults = { ...defaults, imageModel: "small" };
      return read();
    });
    api.startStoryboardBatch.mockImplementation(async () => ({ batchId: "b", revision, batch: { id: "b", state: "done", results: [] } }));
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await vi.advanceTimersByTimeAsync(10);
    const sent = async (what: "still" | "final" = "still") => {
      await hook.now.startBatch(what);
      const { calls } = api.startStoryboardBatch.mock;
      return calls[calls.length - 1][1].runAnyway;
    };
    expect(await sent()).toEqual([]);
    hook.now.runAnyway!.accept("image", true);
    hook.now.runAnyway!.accept("video", true); // Automatic: no model to say yes to
    await vi.advanceTimersByTimeAsync(10);
    expect([hook.now.runAnyway!.accepted("image"), hook.now.runAnyway!.accepted("video")]).toEqual([true, false]);
    const yes = { kind: "image", model: "big", width: 1280, height: 720, seconds: 0 };
    expect(await sent()).toEqual([yes]);
    // Another size asks again; back at the size it was given for it still holds.
    defaults = { ...defaults, width: 1920, height: 1080 };
    await hook.now.reload();
    expect([hook.now.runAnyway!.accepted("image"), await sent()]).toEqual([false, []]);
    defaults = { ...defaults, width: 1280, height: 720, videoModel: "long" };
    await hook.now.reload();
    expect(await sent()).toEqual([yes]);
    // A clip model's yes also names the longest shot.
    hook.now.runAnyway!.accept("video", true);
    await vi.advanceTimersByTimeAsync(10);
    expect(await sent()).toEqual([yes, { kind: "video", model: "long", width: 1280, height: 720, seconds: 6 }]);
    shots = [{ seconds: 4 }, { seconds: 9 }];
    await hook.now.reload();
    expect([hook.now.runAnyway!.accepted("video"), await sent()]).toEqual([false, [yes]]);
    defaults = { ...defaults, finalImageModel: "other" };
    await hook.now.reload();
    expect(await sent("final")).toEqual([]);
    await hook.now.op("set_defaults" as never, {} as never);
    expect(hook.now.runAnyway!.accepted("image")).toBe(false);
    expect(await sent()).toEqual([]);
    hook.unmount();
  });
});
