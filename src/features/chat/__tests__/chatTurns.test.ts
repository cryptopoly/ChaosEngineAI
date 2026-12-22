import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { cancelChatGeneration, cancelModelLoad } = vi.hoisted(() => ({ cancelChatGeneration: vi.fn(), cancelModelLoad: vi.fn() }));
vi.mock("../../../api", () => ({ cancelChatGeneration, cancelModelLoad }));

import { ChatTurns, replyEnded, RETRY_STOP_MS, shownBusyChat } from "../chatTurns";

describe("each chat has its own turn (chat-end QA2 4)", () => {
  let busy: string[];
  let turns: ChatTurns;
  const endLoad = vi.fn((send: () => Promise<unknown>) => send());
  /** A turn whose reply is being read. */
  const reading = (sessionId: string, retry = false) => {
    const turn = turns.begin(sessionId, retry);
    turn.stream = new AbortController();
    return { turn, ended: turn.stream.signal };
  };

  beforeEach(() => {
    vi.useFakeTimers();
    cancelChatGeneration.mockReset().mockResolvedValue({});
    cancelModelLoad.mockReset().mockResolvedValue({});
    endLoad.mockClear();
    busy = [];
    turns = new ChatTurns((ids) => { busy = ids; });
  });
  afterEach(() => vi.useRealTimers());

  it("a reply that ends leaves the other chat's Stop", () => {
    const a = reading("a");
    const b = reading("b", true);
    expect(busy).toEqual(["a", "b"]);
    turns.end(a.turn);
    expect(busy).toEqual(["b"]);
    turns.end(a.turn); // once more, from its own clean-up
    expect(busy).toEqual(["b"]);
    expect(turns.stop("b", endLoad)).toBe(true);
    vi.advanceTimersByTime(RETRY_STOP_MS);
    expect(b.ended.aborted).toBe(true);
  });

  it("Stop ends the reply of its chat only", () => {
    const a = reading("a");
    const b = reading("b");
    turns.stop("b", endLoad);
    expect([a.ended.aborted, b.ended.aborted]).toEqual([false, true]);
    expect(cancelChatGeneration.mock.calls).toEqual([["b"]]);
    expect(busy).toEqual(["a"]);
    turns.begin("b", false); // the next message, before the first turn has cleaned up
    turns.end(b.turn);
    expect(busy).toEqual(["a", "b"]);
  });

  it("a retried reply reads on for a moment, unless Stop is clicked again or the backend is out of reach", async () => {
    const first = reading("a", true);
    turns.stop("a", endLoad);
    vi.advanceTimersByTime(RETRY_STOP_MS - 1);
    expect([first.ended.aborted, busy]).toEqual([false, ["a"]]);
    vi.advanceTimersByTime(1);
    expect(first.ended.aborted).toBe(true);
    turns.end(first.turn);

    const second = reading("a", true);
    turns.stop("a", endLoad);
    turns.stop("a", endLoad);
    expect([second.ended.aborted, busy]).toEqual([true, []]);

    cancelChatGeneration.mockRejectedValue(new Error("offline"));
    const third = reading("a", true);
    turns.stop("a", endLoad);
    await vi.advanceTimersByTimeAsync(0);
    expect(third.ended.aborted).toBe(true);
  });

  it("Stop ends the model load a message began with, and no load of another chat", async () => {
    const a = turns.begin("a", false);
    let loadEnds: () => void = () => undefined;
    a.loading = new Promise<void>((resolve) => { loadEnds = resolve; });
    reading("b");
    turns.stop("b", endLoad);
    expect(cancelModelLoad).not.toHaveBeenCalled();
    turns.stop("a", endLoad);
    expect(cancelModelLoad).toHaveBeenCalledTimes(1);
    expect([a.stopping, busy]).toEqual([true, []]);
    // It is ending until the load has said so, not only until the backend has heard of it.
    const ended = vi.fn();
    void endLoad.mock.results[0].value.then(ended);
    await vi.advanceTimersByTimeAsync(0);
    expect(ended).not.toHaveBeenCalled();
    loadEnds();
    await vi.advanceTimersByTimeAsync(0);
    expect(ended).toHaveBeenCalledTimes(1);
  });

  it("a turn this window does not stream is stopped in the backend", () => {
    expect(turns.stop("elsewhere", endLoad)).toBe(false);
    expect(cancelChatGeneration.mock.calls).toEqual([["elsewhere"]]);
  });

  it("a message sent without a chat belongs to the one the backend makes", () => {
    const turn = turns.begin(null, false);
    expect(busy).toEqual([]);
    turns.setSession(turn, "new");
    expect(busy).toEqual(["new"]);
  });

  it("the page shows the open chat's turn before any other", () => {
    expect(shownBusyChat(["a", "b"], "b", undefined)).toBe("b");
    expect(shownBusyChat(["a"], "b", undefined)).toBe("a");
    expect(shownBusyChat(["a"], "b", "b")).toBe("b"); // it runs on without this window
    expect(shownBusyChat([], "b", undefined)).toBeNull();
  });

  it("a reply is read aloud when it ends, also while another chat still writes, and only in the open chat", () => {
    expect(replyEnded("b", null, "b")).toBe(true);
    expect(replyEnded("b", "a", "b")).toBe(true);
    expect(replyEnded("b", "b", "b")).toBe(false);
    expect(replyEnded("a", null, "b")).toBe(false);
    expect(replyEnded("a", "b", "b")).toBe(false);
    expect(replyEnded(null, "b", "b")).toBe(false);
  });
});
