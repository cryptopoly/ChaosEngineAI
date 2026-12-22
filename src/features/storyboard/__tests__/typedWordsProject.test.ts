/** Typed words and the project they belong to (ST-11): why a save was refused, and nothing kept once it is deleted. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactElement, ReactNode } from "react";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), runStoryboardOp: vi.fn(), deleteStoryboardProject: vi.fn(async () => undefined) }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));
const card = { id: "p1", name: "Film", project: { id: "p1", name: "Film", revision: 3, batches: [], shots: [] } };
vi.mock("../useStoryboardProjects", () => ({ useStoryboardProjects: () => ({ cards: [card], loading: false, error: null, refresh: async () => undefined }) }));

import { StoryboardApiError } from "../../../api";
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
