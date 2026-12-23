/** A music list that could not be read is not known yet: it never reads as "no model installed". */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ getMusicCatalog: vi.fn() }));
vi.mock("../../../../../api", () => api);

import { mountHook } from "../../../__tests__/hookRunner";
import { useAudioModels } from "../audioModels";

const catalog = { families: [{ kind: "music", variants: [{ id: "ace", name: "ACE", ready: true }] }] };

describe("useAudioModels", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("stays unknown after a failed read, reads again while it is shown, and stops once it is closed", async () => {
    api.getMusicCatalog.mockRejectedValue(new Error("offline"));
    const closed = mountHook(() => useAudioModels());
    await vi.advanceTimersByTimeAsync(0);
    expect(closed.now).toBeNull();
    closed.unmount();
    await vi.advanceTimersByTimeAsync(120_000);
    expect(api.getMusicCatalog).toHaveBeenCalledTimes(1);

    const hook = mountHook(() => useAudioModels());
    await vi.advanceTimersByTimeAsync(2_000);
    expect(api.getMusicCatalog).toHaveBeenCalledTimes(3);
    expect(hook.now).toBeNull();
    api.getMusicCatalog.mockResolvedValue(catalog);
    await vi.advanceTimersByTimeAsync(4_000);
    expect(hook.now?.music.map((row) => row.id)).toEqual(["ace"]);
    await vi.advanceTimersByTimeAsync(120_000);
    expect(api.getMusicCatalog).toHaveBeenCalledTimes(4);
  });
});
