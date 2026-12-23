import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountHook } from "../../features/storyboard/__tests__/hookRunner";
import { LOOK_AGAIN_MS, useLookAgain } from "../useLookAgain";

/** After an app update the backend repairs the engines' own Python in the background; the first status may say "missing". */
describe("an engine that reads as missing is asked about once more", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it("once, and only when it is missing", async () => {
    const look = vi.fn(async () => undefined);
    let missing = false;
    const hook = mountHook(() => useLookAgain(missing, look));
    await vi.advanceTimersByTimeAsync(10 * LOOK_AGAIN_MS);
    expect(look).not.toHaveBeenCalled();
    missing = true;
    hook.rerender();
    await vi.advanceTimersByTimeAsync(10 * LOOK_AGAIN_MS);
    expect(look).toHaveBeenCalledTimes(1);
    // Removed later in Settings: known, not in repair.
    missing = false;
    hook.rerender();
    missing = true;
    hook.rerender();
    await vi.advanceTimersByTimeAsync(10 * LOOK_AGAIN_MS);
    expect(look).toHaveBeenCalledTimes(1);
    hook.unmount();
  });

  it("not when an install or the first answer settles it before", async () => {
    const look = vi.fn(async () => undefined);
    let missing = true;
    const hook = mountHook(() => useLookAgain(missing, look));
    await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS / 2);
    missing = false;
    hook.rerender();
    await vi.advanceTimersByTimeAsync(10 * LOOK_AGAIN_MS);
    expect(look).not.toHaveBeenCalled();
    hook.unmount();
  });
});
