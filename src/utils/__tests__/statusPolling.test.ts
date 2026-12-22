import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { followStatus } from "../statusPolling";

describe("followStatus", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  const run = (fetchStatus: () => Promise<{ running: boolean }>, maxFailures = 5) => {
    const seen: Array<{ running: boolean }> = [];
    const onGiveUp = vi.fn();
    const stop = followStatus({
      fetchStatus,
      onStatus: (s) => seen.push(s),
      isDone: (s) => !s.running,
      onGiveUp,
      intervalMs: 100,
      maxFailures,
    });
    return { seen, onGiveUp, stop };
  };

  it("keeps polling after a single failed request", async () => {
    const fetchStatus = vi
      .fn<() => Promise<{ running: boolean }>>()
      .mockRejectedValueOnce(new Error("blip"))
      .mockResolvedValueOnce({ running: true })
      .mockResolvedValue({ running: false });
    const { seen, onGiveUp } = run(fetchStatus);
    await vi.advanceTimersByTimeAsync(300);
    expect(onGiveUp).not.toHaveBeenCalled();
    expect(seen).toEqual([{ running: true }, { running: false }]);
    await vi.advanceTimersByTimeAsync(500);
    expect(fetchStatus).toHaveBeenCalledTimes(3); // stopped once done
  });

  it("gives up after consecutive failures and reports the last error", async () => {
    const fetchStatus = vi.fn<() => Promise<{ running: boolean }>>().mockRejectedValue(new Error("gone"));
    const { onGiveUp } = run(fetchStatus, 3);
    await vi.advanceTimersByTimeAsync(250);
    expect(onGiveUp).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(100);
    expect(onGiveUp).toHaveBeenCalledTimes(1);
    expect((onGiveUp.mock.calls[0][0] as Error).message).toBe("gone");
    await vi.advanceTimersByTimeAsync(500);
    expect(fetchStatus).toHaveBeenCalledTimes(3);
  });

  it("counts only failures in a row", async () => {
    const fetchStatus = vi
      .fn<() => Promise<{ running: boolean }>>()
      .mockRejectedValueOnce(new Error("a"))
      .mockRejectedValueOnce(new Error("b"))
      .mockResolvedValueOnce({ running: true })
      .mockRejectedValueOnce(new Error("c"))
      .mockRejectedValueOnce(new Error("d"))
      .mockResolvedValue({ running: false });
    const { onGiveUp } = run(fetchStatus, 3);
    await vi.advanceTimersByTimeAsync(1000);
    expect(onGiveUp).not.toHaveBeenCalled();
  });

  it("asks at once when told to, then on its timer", async () => {
    const fetchStatus = vi
      .fn<() => Promise<{ running: boolean }>>()
      .mockRejectedValueOnce(new Error("blip"))
      .mockResolvedValue({ running: false });
    const seen: Array<{ running: boolean }> = [];
    followStatus({
      fetchStatus, onStatus: (s) => seen.push(s), isDone: (s) => !s.running, onGiveUp: vi.fn(), intervalMs: 100, atOnce: true,
    });
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(99);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(500);
    expect(seen).toEqual([{ running: false }]);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
  });

  it("stops when asked", async () => {
    const fetchStatus = vi.fn<() => Promise<{ running: boolean }>>().mockResolvedValue({ running: true });
    const { stop } = run(fetchStatus);
    await vi.advanceTimersByTimeAsync(250);
    stop();
    const calls = fetchStatus.mock.calls.length;
    await vi.advanceTimersByTimeAsync(500);
    expect(fetchStatus).toHaveBeenCalledTimes(calls);
  });

  it("waits for the answer to the last request, so one long stall is one failure", async () => {
    const fetchStatus = vi
      .fn<() => Promise<{ running: boolean }>>()
      .mockImplementationOnce(() => new Promise((_, reject) => setTimeout(() => reject(new Error("timed out")), 1000)))
      .mockResolvedValue({ running: false });
    const { seen, onGiveUp } = run(fetchStatus);
    await vi.advanceTimersByTimeAsync(1000);
    expect(fetchStatus).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(200);
    expect(onGiveUp).not.toHaveBeenCalled();
    expect(seen).toEqual([{ running: false }]);
  });

  it("rests while the window is hidden and asks at once when it shows", async () => {
    const page = Object.assign(new EventTarget(), { visibilityState: "visible" });
    vi.stubGlobal("document", page);
    const show = (state: string) => {
      page.visibilityState = state;
      page.dispatchEvent(new Event("visibilitychange"));
    };
    const fetchStatus = vi.fn<() => Promise<{ running: boolean }>>().mockResolvedValue({ running: true });
    const { stop } = run(fetchStatus);
    await vi.advanceTimersByTimeAsync(250);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    show("hidden");
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetchStatus).toHaveBeenCalledTimes(2);
    show("visible");
    expect(fetchStatus).toHaveBeenCalledTimes(3);
    stop();
    show("hidden");
    show("visible");
    await vi.advanceTimersByTimeAsync(500);
    expect(fetchStatus).toHaveBeenCalledTimes(3);
    vi.unstubAllGlobals();
  });
});
