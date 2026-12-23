import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatSession } from "../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

type Answer = Record<string, unknown>;

const row = (id: string, rev: string, over: Partial<ChatSession> = {}) => ({ id, title: id, updatedAt: "now", model: "M", cacheLabel: "f16", messageCount: 2, rev, ...over });
const whole: Answer = {
  known: "run1-5", chatIds: ["a", "b"], chatRows: [row("a", "run1-4"), row("b", "run1-5", { messageCount: 0 })],
  featuredModels: [{ id: "family" }], library: [{ path: "/m" }], benchmarks: [], runtime: { state: "idle" },
};

/** Each request gets an answer that the test gives when it wants to. */
let waiting: { accept: string | null; answer: (body: Answer) => void }[];
let getWorkspace: typeof import("./workspace").getWorkspace;

beforeEach(async () => {
  waiting = [];
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    if (!String(url).endsWith("/api/workspace")) return Promise.resolve(new Response("{}"));
    return new Promise<Response>((resolve) => {
      waiting.push({ accept: new Headers(init?.headers).get("Accept"), answer: (body) => resolve(new Response(JSON.stringify(body))) });
    });
  }));
  vi.resetModules(); // nothing seen yet
  ({ getWorkspace } = await import("./index"));
});
afterEach(() => vi.unstubAllGlobals());

async function ask() {
  const n = waiting.length;
  const workspace = getWorkspace();
  await vi.waitFor(() => expect(waiting.length).toBe(n + 1));
  return { workspace, ...waiting[n] };
}

async function poll(body: Answer) {
  const { workspace, answer, accept } = await ask();
  answer(body);
  return { workspace: await workspace, accept };
}

describe("getWorkspace (PF-5)", () => {
  it("lists the chats without their messages and says which of them have some to read", async () => {
    const { workspace, accept } = await poll(whole);
    expect(accept).toBe("application/json;page=new");
    expect(workspace.chatSessions).toMatchObject([{ id: "a", messages: [], unread: true }, { id: "b", messages: [], shownRev: "run1-5" }]);
    expect(workspace.chatSessions[0].shownRev).toBeUndefined();
    expect(workspace.chatSessions[1].unread).toBeUndefined();
    expect(Object.keys(workspace)).not.toContain("chatRows");
  });

  it("fills in what an answer leaves out, with the same objects", async () => {
    const first = (await poll(whole)).workspace;
    const { workspace, accept } = await poll({ known: "run1-7", chatIds: ["b", "a"], chatRows: [row("b", "run1-7", { title: "New" })], runtime: { state: "loaded" } });
    expect(accept).toBe("application/json;page=run1-5");
    expect(workspace.chatSessions.map((chat) => chat.title)).toEqual(["New", "a"]);
    expect(workspace.chatSessions[1]).toBe(first.chatSessions[0]);
    expect(workspace.library).toBe(first.library);
    expect(workspace.featuredModels).toBe(first.featuredModels);
    expect(workspace.runtime).toEqual({ state: "loaded" });
  });

  it("drops a chat that is gone and takes a list that changed, an empty one too", async () => {
    await poll(whole);
    const { workspace } = await poll({ known: "run1-8", chatIds: ["b"], chatRows: [], library: [] });
    expect(workspace.chatSessions.map((chat) => chat.id)).toEqual(["b"]);
    expect(workspace.library).toEqual([]);
    expect(workspace.featuredModels).toHaveLength(1);
  });

  it("does not go back to an answer that was overtaken by a later one", async () => {
    await poll(whole);
    const slow = await ask();
    const { workspace } = await poll({ known: "run1-9", chatRows: [row("a", "run1-9", { title: "Later" })] });
    expect(workspace.chatSessions[0].title).toBe("Later");
    slow.answer({ known: "run1-6", chatRows: [row("a", "run1-6", { title: "Earlier" })], library: [{ path: "/old" }] });
    const late = await slow.workspace;
    expect(late.chatSessions[0].title).toBe("Later");
    expect(late.library).toEqual([{ path: "/m" }]);
    expect((await ask()).accept).toBe("application/json;page=run1-9");
  });

  it("starts over when the backend did", async () => {
    await poll(whole);
    const { workspace } = await poll({ ...whole, known: "run2-1", chatIds: ["c"], chatRows: [row("c", "run2-1")], library: [] });
    expect(workspace.chatSessions.map((chat) => chat.id)).toEqual(["c"]);
    expect(workspace.library).toEqual([]);
    expect((await ask()).accept).toBe("application/json;page=run2-1");
  });

  it("takes whole chats as they are", async () => {
    const chat = { ...row("a", ""), rev: undefined, messages: [{ role: "user", text: "Hi" }] };
    expect((await poll({ chatSessions: [chat], library: [] })).workspace.chatSessions[0].messages).toHaveLength(1);
  });
});
