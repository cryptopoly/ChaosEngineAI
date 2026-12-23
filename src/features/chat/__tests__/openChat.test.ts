import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatSession } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { readChat } from "../openChat";
import { filterSessions } from "../sessionSearch";

const chat = { id: "a", title: "Boats", messages: [] } as unknown as ChatSession;

describe("readChat (PF-5)", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("asks again until the chat is there, once each time", async () => {
    const read = vi.fn<(id: string) => Promise<ChatSession>>().mockRejectedValueOnce(new Error("busy")).mockResolvedValue(chat);
    const onRead = vi.fn();
    readChat("a", onRead, read);
    await vi.advanceTimersByTimeAsync(4_000);
    expect(read).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(read).toHaveBeenCalledTimes(2);
    expect(onRead.mock.calls).toEqual([[chat]]);
  });

  it("leaves an answer that comes after another chat was opened, and does not ask again", async () => {
    const onRead = vi.fn();
    const read = vi.fn(() => Promise.reject(new Error("busy")));
    readChat("a", onRead, () => Promise.resolve(chat))();
    const stop = readChat("a", onRead, read);
    await vi.advanceTimersByTimeAsync(0);
    stop();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(onRead).not.toHaveBeenCalled();
    expect(read).toHaveBeenCalledTimes(1);
  });
});

describe("filterSessions with the backend's finds", () => {
  it("adds the chats whose messages are not here, and keeps the order of the list", () => {
    const sessions = ["Trip", "Boats", "Cars"].map((title) => ({ ...chat, id: title, title }));
    expect(filterSessions(sessions, "boat", new Set(["Trip"])).map((s) => s.id)).toEqual(["Trip", "Boats"]);
    expect(filterSessions(sessions, "boat", null).map((s) => s.id)).toEqual(["Boats"]);
    expect(filterSessions(sessions, " ", new Set(["Trip"]))).toBe(sessions);
  });
});
