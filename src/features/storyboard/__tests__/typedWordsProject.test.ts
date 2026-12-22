/** Typed words and the project they belong to (ST-11): why a save was refused, and nothing kept once it is deleted. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactElement, ReactNode } from "react";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), runStoryboardOp: vi.fn(), deleteStoryboardProject: vi.fn(async () => undefined) }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));
const card = { id: "p1", name: "Film", project: { id: "p1", name: "Film", revision: 3, batches: [], shots: [] } };
vi.mock("../useStoryboardProjects", () => ({ useStoryboardProjects: () => ({ cards: [card], loading: false, error: null, refresh: async () => undefined }) }));

import { StoryboardApiError, StoryboardRevisionConflict } from "../../../api";
import { ConfirmDialog } from "../ConfirmDialog";
import { ProjectCard } from "../ProjectCard";
import { ProjectListTab } from "../ProjectListTab";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

const storage = new Map<string, string>();
const TYPED = "chaosengine.studio.typedWords";
const UNSAVED = "chaosengine.studio.unsavedText";
const payload = (revision: number, brief: string) =>
  ({ project: { id: "p1", name: "Film", revision, batches: [], shots: [], plan: { brief } }, timeline: { total: 0 }, guide: null });
const flush = () => vi.advanceTimersByTimeAsync(10);

beforeEach(() => {
  vi.useFakeTimers();
  storage.clear();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, value: string) => void storage.set(key, value),
    removeItem: (key: string) => void storage.delete(key),
  });
  for (const key of [TYPED, UNSAVED]) storage.set(key, JSON.stringify({ p2: { "lyrics": { text: "other project" } } }));
  api.getStoryboardProject.mockResolvedValue(payload(5, "old"));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function typeBrief(text: string, refusal: Error) {
  api.runStoryboardOp.mockRejectedValue(refusal);
  const hook = mountHook(() => useStoryboard(true, "p1"));
  await flush();
  const { typed } = hook.now;
  typed!.attach("overview:brief", "old", {});
  typed!.type("overview:brief", text);
  typed!.leave("overview:brief");
  await flush();
  return { hook, typed: typed! };
}

describe("typed words of a project", () => {
  it("a refused save says why, in the backend's words", async () => {
    const { hook, typed } = await typeBrief("mine", new StoryboardApiError("The brief must be at most 8000 characters.", 422));
    expect(typed.read("overview:brief")).toMatchObject({ text: "mine", failed: true, reason: "The brief must be at most 8000 characters." });
    expect(storage.get(TYPED)).toContain("mine");
    hook.unmount();
  });

  it("no words are kept or sent once the project is gone", async () => {
    const { hook, typed } = await typeBrief("mine", new Error("no answer"));
    expect(storage.get(TYPED)).toContain("mine");
    api.getStoryboardProject.mockRejectedValue(new StoryboardApiError("Not found", 404)); // deleted in another window
    await hook.now.reload();
    await flush();
    expect(hook.now.notFound).toBe(true);
    expect(JSON.parse(storage.get(TYPED)!)).not.toHaveProperty("p1");
    const sent = api.runStoryboardOp.mock.calls.length;
    typed.retry();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(api.runStoryboardOp.mock.calls.length).toBe(sent);
    hook.unmount();
  });

  it("deleting a project in the list takes its words along, and leaves the other projects'", async () => {
    for (const key of [TYPED, UNSAVED]) storage.set(key, JSON.stringify({ ...JSON.parse(storage.get(key)!), p1: { "lyrics": { text: "mine" } } }));
    vi.stubGlobal("document", Object.assign(new EventTarget(), { querySelector: () => null }));
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const list = mountHook(() => ProjectListTab({ backendOnline: true, onOpenProject: () => undefined }));
    find(list.now, ProjectCard).onDelete();
    await flush();
    find(list.now, ConfirmDialog).onConfirm();
    await flush();
    expect(api.deleteStoryboardProject).toHaveBeenCalledWith("p1", 3);
    for (const key of [TYPED, UNSAVED]) expect(Object.keys(JSON.parse(storage.get(key)!))).toEqual(["p2"]);
    list.unmount();
  });
});

describe("a project left for the list and opened again in the same window", () => {
  const BRIEF = "overview:brief";
  const kept = () => JSON.parse(storage.get(TYPED)!) as Record<string, unknown>;

  /** The backend's project: a save is refused when it comes from an older one; `away`: no save is answered. */
  function backend() {
    const at = { brief: "old", revision: 5, away: true, saves: [] as string[] };
    api.getStoryboardProject.mockImplementation(async () => payload(at.revision, at.brief));
    api.runStoryboardOp.mockImplementation(async (_id: string, revision: number, _op: string, { brief }: { brief: string }) => {
      if (at.away) throw new Error("no answer");
      if (revision !== at.revision) throw new StoryboardRevisionConflict("Changed", payload(at.revision, at.brief).project as never);
      at.saves.push(brief);
      at.brief = brief;
      at.revision += 1;
      return payload(at.revision, at.brief);
    });
    return at;
  }
  async function open() {
    const hook = mountHook(() => useStoryboard(true, "p1"));
    await flush();
    hook.now.typed!.attach(BRIEF, hook.now.project!.plan!.brief, {});
    return hook;
  }
  /** Leave for the list: the field goes with its words in it. */
  function leave(hook: Awaited<ReturnType<typeof open>>) {
    hook.now.typed!.leave(BRIEF);
    hook.unmount();
  }

  it("words given up are not saved by what the project left running", async () => {
    const at = backend();
    const first = await open();
    first.now.typed!.type(BRIEF, "mine");
    leave(first);
    await flush();
    const second = await open();
    expect(second.now.typed!.read(BRIEF)).toMatchObject({ text: "mine", failed: true });
    second.now.typed!.discard(BRIEF);
    expect(second.now.typed!.read(BRIEF)).toBeNull();
    at.away = false;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(at.saves).toEqual([]);
    expect(kept()).not.toHaveProperty("p1");
    second.unmount();
  });

  it("a save still on its way is waited for, so words given up are not in it", async () => {
    const at = backend();
    at.away = false;
    const first = await open();
    const take = api.runStoryboardOp.getMockImplementation()!;
    let arrive = () => undefined as void;
    api.runStoryboardOp.mockImplementationOnce((...args: unknown[]) => new Promise((resolve) => { arrive = () => resolve(take(...args)); }));
    first.now.typed!.type(BRIEF, "mine");
    leave(first);
    await flush();
    const second = mountHook(() => useStoryboard(true, "p1"));
    await flush();
    expect(second.now.project).toBeNull();
    arrive();
    await flush();
    expect(second.now.project!.plan!.brief).toBe("mine");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(at.saves).toEqual(["mine"]);
    expect(second.now.typed!.read(BRIEF)).toBeNull();
    expect(kept()).not.toHaveProperty("p1");
    second.unmount();
  });

  it("words not saved yet are saved, once, by the project as it is open now", async () => {
    const at = backend();
    const first = await open();
    first.now.typed!.type(BRIEF, "mine");
    leave(first);
    await flush();
    const second = await open();
    at.away = false;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(at.saves).toEqual(["mine"]);
    expect(second.now.project!.plan!.brief).toBe("mine"); // not only in the one that was left
    expect(second.now.typed!.read(BRIEF)).toMatchObject({ text: "mine", failed: false, old: null });
    expect(kept()).not.toHaveProperty("p1");
    second.unmount();
  });

  it("words not saved yet are still saved while the list is open", async () => {
    const at = backend();
    const first = await open();
    first.now.typed!.type(BRIEF, "mine");
    leave(first);
    await flush();
    at.away = false;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(at.saves).toEqual(["mine"]);
    expect(kept()).not.toHaveProperty("p1");
  });

  it("deleted from the list, its words do not come back into the storage", async () => {
    backend();
    const first = await open();
    first.now.typed!.type(BRIEF, "mine");
    leave(first);
    await flush();
    expect(kept()).toHaveProperty("p1");
    vi.stubGlobal("document", Object.assign(new EventTarget(), { querySelector: () => null }));
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const list = mountHook(() => ProjectListTab({ backendOnline: true, onOpenProject: () => undefined }));
    find(list.now, ProjectCard).onDelete();
    await flush();
    find(list.now, ConfirmDialog).onConfirm();
    await flush();
    const sent = api.runStoryboardOp.mock.calls.length;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(api.runStoryboardOp.mock.calls.length).toBe(sent);
    expect(kept()).not.toHaveProperty("p1");
    list.unmount();
  });
});

/** The props of the first element of this component in what was drawn. */
function find(node: ReactNode, type: unknown): Record<string, () => void> {
  const all: ReactNode[] = [node];
  while (all.length > 0) {
    const one = all.shift();
    if (Array.isArray(one)) all.push(...one);
    else if (one && typeof one === "object" && "props" in one) {
      const { type: is, props } = one as ReactElement<{ children?: ReactNode }>;
      if (is === type) return props as never;
      all.push(props.children);
    }
  }
  throw new Error("not on the page");
}
