/**
 * SF-03: a click made just before a picture or clip is saved is sent again at the new revision; one that would undo
 * what another window or the run did is not, and says so. The hook runs without a DOM against a stand-in that keeps one
 * project, as the backend does.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

type Shot = Record<string, unknown> & { id: string };
const server = vi.hoisted(() => ({
  project: {} as Record<string, unknown>,
  sent: [] as Array<{ name: string; revision: number }>,
  /** Runs while a change is on its way: a take that finishes, another window. */
  meanwhile: null as (() => void) | null,
}));
const shots = () => server.project.shots as Shot[];
const save = (change: () => void) => {
  change();
  server.project = structuredClone({ ...server.project, revision: (server.project.revision as number) + 1 });
};
vi.mock("../../../api", async (original) => {
  const real = await original<typeof import("../../../api")>();
  const payload = () => ({ project: structuredClone(server.project), timeline: { total: 0, shots: [] } });
  const changed = (name: string, revision: number, change: () => void) => {
    server.sent.push({ name, revision });
    const meanwhile = server.meanwhile;
    server.meanwhile = null;
    meanwhile?.();
    if (revision !== server.project.revision) throw new real.StoryboardRevisionConflict("The project changed.", payload().project as never);
    save(change);
    return payload();
  };
  return {
    ...real,
    getStoryboardProject: async () => payload(),
    getStoryboardBatch: async () => ({ batch: { id: "b", state: "paused", results: [] }, revision: server.project.revision }),
    runStoryboardOp: async (_id: string, revision: number, name: string, args: Record<string, unknown>) => changed(name, revision, () => {
      if (name === "remove_shot") server.project.shots = shots().filter((shot) => shot.id !== args.shotId);
      else if (name === "edit_project") server.project.name = args.name;
      else if (name === "pick_take") shots().find((shot) => shot.id === args.shotId)!.activeTake = args.takeId;
      else Object.assign(shots().find((shot) => shot.id === args.shotId)!, { ...args, shotId: undefined });
    }),
    undoStoryboard: async (_id: string, revision: number) => changed("undo", revision, () => undefined),
    resumeStoryboardBatch: async (_id: string, _batch: string, revision: number) => {
      changed("resume", revision, () => { server.project.batches = [{ id: "b", state: "running", results: [] }]; });
      return { batch: { id: "b", state: "running", results: [] }, revision: server.project.revision };
    },
  };
});

import { onlyRunsDiffer, sendAgain } from "../sendAgain";
import { forgetWords } from "../typedWords";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

const shot = (id: string): Shot => ({ id, title: id, seconds: 5, locked: false, redo: false, kept: false, clipSize: "draft", vocalClip: null, status: "running", takes: [{ id: "t1" }], activeTake: "t1", stillPrompt: "a boat" });
const finishTake = (id = "a") => save(() => Object.assign(shots().find((one) => one.id === id)!, { takes: [{ id: "t1" }, { id: "t2" }], activeTake: "t2", status: "done" }));
const elsewhere = (id: string, fields: object) => save(() => Object.assign(shots().find((one) => one.id === id)!, fields));

beforeEach(() => {
  vi.useFakeTimers();
  forgetWords("p");
  server.project = {
    id: "p", name: "Film", revision: 1, defaults: { style: "ink" }, export: {}, plan: { brief: "old" }, shots: [shot("a"), shot("b")], audio: [], captions: [], batches: [],
    references: { characters: [{ id: "r", name: "Ann", candidates: [] }], places: [], styles: [] }, undoStack: [1], redoStack: [],
  };
  Object.assign(server, { sent: [], meanwhile: null });
});
afterEach(() => vi.useRealTimers());

async function open() {
  const m = mountHook(() => useStoryboard(true, "p"));
  await vi.advanceTimersByTimeAsync(10);
  expect(m.now.project?.id).toBe("p");
  return m;
}
async function done<T>(work: Promise<T>): Promise<T> {
  await vi.advanceTimersByTimeAsync(50);
  return await work;
}

describe("a change that something else overtook", () => {
  it("lands when only a take was finished meanwhile, on the same shot too", async () => {
    const m = await open();
    server.meanwhile = () => finishTake();
    expect(await done(m.now.op("edit_shot", { shotId: "a", seconds: 6 }))).toBe(true);
    expect(shots()[0]).toMatchObject({ seconds: 6, activeTake: "t2" }); // the take is kept
    expect(m.now.project?.shots[0].seconds).toBe(6);
    expect([m.now.notice, m.now.error, server.sent.length]).toEqual([null, null, 2]);
    m.unmount();
  });

  it("lands beside another window's change of another field, and never over a change of the same one", async () => {
    const [one, two] = [await open(), await open()];
    expect(await done(two.now.op("edit_shot", { shotId: "a", title: "Harbour" }))).toBe(true);
    expect(await done(one.now.op("edit_shot", { shotId: "a", seconds: 7 }))).toBe(true); // it is behind
    expect(shots()[0]).toMatchObject({ title: "Harbour", seconds: 7 });
    expect(await done(two.now.op("edit_shot", { shotId: "a", seconds: 3 }))).toBe(false);
    expect(shots()[0].seconds).toBe(7);
    expect([two.now.notice, two.now.project?.shots[0].seconds]).toEqual(["conflict", 7]);
    one.unmount();
    two.unmount();
  });

  it("does not remove a shot that another window worked on, nor touch one that is gone", async () => {
    const m = await open();
    server.meanwhile = () => elsewhere("b", { stillPrompt: "a new boat" });
    expect(await done(m.now.op("remove_shot", { shotId: "b" }))).toBe(false);
    expect(shots()).toHaveLength(2);
    server.meanwhile = () => save(() => { server.project.shots = shots().slice(0, 1); });
    expect(await done(m.now.op("edit_shot", { shotId: "b", seconds: 9 }))).toBe(false);
    expect(server.sent).toHaveLength(2); // neither was sent again
    server.meanwhile = () => finishTake("a");
    expect(await done(m.now.op("remove_shot", { shotId: "a" }))).toBe(true);
    m.unmount();
  });

  it("does not put an older take back over the one a run just made", async () => {
    const m = await open();
    server.meanwhile = () => finishTake();
    expect(await done(m.now.op("pick_take", { shotId: "a", takeId: "t1" }))).toBe(false);
    expect([shots()[0].activeTake, m.now.notice]).toEqual(["t2", "conflict"]);
    server.meanwhile = () => finishTake("b");
    expect(await done(m.now.op("pick_take", { shotId: "a", takeId: "t1" }))).toBe(true);
    m.unmount();
  });

  it("is sent three times more, not for ever", async () => {
    const m = await open();
    const often = (times: number) => () => { finishTake("b"); server.meanwhile = times > 1 ? often(times - 1) : null; };
    server.meanwhile = often(3);  // a take saves the shot, the batch and its end within a moment
    expect(await done(m.now.op("edit_shot", { shotId: "a", seconds: 6 }))).toBe(true);
    expect([server.sent.length, m.now.notice, shots()[0].seconds]).toEqual([4, null, 6]);
    server.meanwhile = often(9);
    expect(await done(m.now.op("edit_shot", { shotId: "a", seconds: 7 }))).toBe(false);
    expect([server.sent.length, m.now.notice, shots()[0].seconds]).toEqual([8, "conflict", 6]);
    m.unmount();
  });

  it("is not sent over a change of the same thing that comes while it is sent again", async () => {
    const m = await open();
    server.meanwhile = () => { finishTake("b"); server.meanwhile = () => elsewhere("a", { seconds: 9 }); };
    expect(await done(m.now.op("edit_shot", { shotId: "a", seconds: 6 }))).toBe(false);
    expect([server.sent.length, m.now.notice, shots()[0].seconds]).toEqual([2, "conflict", 9]);
    m.unmount();
  });

  it("Undo and Resume land over a finished take; Undo not over another window's step", async () => {
    const m = await open();
    server.meanwhile = () => finishTake();
    expect(await done(m.now.undo())).toBe(true);
    server.meanwhile = () => save(() => { server.project.undoStack = [1, 9]; });
    expect(await done(m.now.undo())).toBe(false);
    save(() => { server.project.batches = [{ id: "b", state: "paused", results: [] }]; });
    await done(m.now.reload());
    server.meanwhile = () => elsewhere("b", { title: "Harbour" });
    expect(await done(m.now.resumeBatch!())).toBe(true);
    expect(m.now.batch?.state).toBe("running");
    expect(m.now.project?.shots[1].title).toBe("Harbour");
    m.unmount();
  });
});

describe("sendAgain", () => {
  const now = (change: (p: Record<string, never>) => void) => {
    const next = structuredClone(server.project) as Record<string, never>;
    change(next);
    return next as unknown as StoryboardProject;
  };
  const before = () => server.project as unknown as StoryboardProject;
  const p = (value: unknown) => value as { [key: string]: never };

  it("compares what the change is about", () => {
    const style = now((n) => Object.assign(p(n.defaults), { style: "oil" }));
    expect(sendAgain(before(), style, "edit_project", { name: "New" })).toBe(true);
    expect(sendAgain(before(), style, "edit_project", { defaults: { style: "photo" } as never })).toBe(false);
    const brief = now((n) => Object.assign(p(n.plan), { brief: "theirs" }));
    expect(sendAgain(before(), brief, "set_plan", { brief: "mine" })).toBe(false);
    expect(sendAgain(before(), brief, "set_flow", { step: "shots" })).toBe(true);
    const cue = now((n) => { n.captions = [{ id: "c1", text: "Hi" }] as never; });
    expect(sendAgain(before(), cue, "set_captions", { cues: [] })).toBe(false);
    expect(sendAgain(before(), cue, "reorder", { order: ["b", "a"] })).toBe(true);
    const longer = now((n) => Object.assign((n.shots as Shot[])[1], { seconds: 8 }));
    expect(sendAgain(before(), longer, "set_lengths", { seconds: { a: 4 } })).toBe(true);
    expect(sendAgain(before(), longer, "set_lengths", { seconds: { a: 4, b: 4 } })).toBe(false);
    expect(sendAgain(before(), longer, "set_clip_size", { size: "full" })).toBe(true);
    const picture = now((n) => Object.assign((p(n.references).characters as unknown as Shot[])[0], { candidates: ["c1"] }));
    expect(sendAgain(before(), picture, "edit_reference", { refId: "r", addImage: "x.png" })).toBe(true);
    expect(sendAgain(before(), picture, "discard_candidates", { refId: "r" })).toBe(false); // it would throw the new one away unseen
    expect(sendAgain(before(), longer, "apply_plan", { mode: "replace", shots: [] })).toBe(false);
    expect(onlyRunsDiffer(before(), longer)).toBe(false);
  });
});
