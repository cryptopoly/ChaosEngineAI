import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const status = vi.hoisted(() => vi.fn());
vi.mock("../../../api", () => ({ convertModel: vi.fn(), getConversionStatus: status }));

import { followRunningConversion } from "../conversionActions";

const REQUEST = { modelRef: "org/Model", path: "/models/Model", quantize: true, qBits: 8, qGroupSize: 32, dtype: "bfloat16", measureQuality: true };
const RESULT = { sourceLabel: "Model", outputPath: "/out" };
const answer = (job: unknown, elapsedSeconds = 0) => ({ progress: { active: true, elapsedSeconds }, job });

function deps(path = "") {
  return {
    showFinished: true,
    conversionDraft: { modelRef: "", path, hfRepo: "", outputPath: "", quantize: true, qBits: 4, qGroupSize: 64, dtype: "float16", measureQuality: true },
    setConversionDraft: vi.fn(), setError: vi.fn(), setConversionStartedAt: vi.fn(), setConversionError: vi.fn(),
    setShowConversionModal: vi.fn(), setLastConversion: vi.fn(), refreshWorkspace: vi.fn(async () => undefined), activeChatId: "",
  };
}

beforeEach(() => {
  vi.useFakeTimers({ now: 100_000 });
  status.mockReset();
});
afterEach(() => vi.useRealTimers());

describe("followRunningConversion (MS-15)", () => {
  it("shows a conversion that this window did not start, and then its result", async () => {
    const running = answer({ request: REQUEST, conversion: null, error: null }, 12);
    status.mockResolvedValue(running);
    const page = deps();
    const done = followRunningConversion(page);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(page.setShowConversionModal).toHaveBeenCalledWith(true);
    expect(page.setConversionStartedAt.mock.calls).toEqual([[88_000]]);
    expect(page.setConversionDraft).toHaveBeenCalledWith(expect.objectContaining({ path: "/models/Model", qBits: 8, dtype: "bfloat16", outputPath: "" }));

    status.mockRejectedValueOnce(new Error("busy")); // a missed answer changes nothing
    status.mockResolvedValue(answer({ request: REQUEST, conversion: RESULT, error: null }));
    await vi.advanceTimersByTimeAsync(5_000);
    await done;
    expect(page.setLastConversion).toHaveBeenLastCalledWith(RESULT);
    expect(page.setConversionStartedAt).toHaveBeenLastCalledWith(null);
    expect(page.setShowConversionModal).toHaveBeenCalledTimes(1);
    expect(page.refreshWorkspace).toHaveBeenCalledTimes(1);
  });

  it("says why it failed, and closes when a restarted backend knows nothing of it", async () => {
    for (const [end, message] of [[{ request: REQUEST, conversion: null, error: "Conversion cancelled" }, "Conversion cancelled"], [null, null]] as const) {
      status.mockResolvedValueOnce(answer({ request: REQUEST, conversion: null, error: null })).mockResolvedValue(answer(end));
      const page = deps();
      const done = followRunningConversion(page);
      await vi.advanceTimersByTimeAsync(5_000);
      await done;
      if (message) expect(page.setConversionError).toHaveBeenLastCalledWith(message);
      else expect(page.setShowConversionModal).toHaveBeenLastCalledWith(false);
      expect(page.setConversionStartedAt).toHaveBeenLastCalledWith(null);
    }
  });

  it("shows the result of one that ended meanwhile, unless another source is picked already or the window had it", async () => {
    status.mockResolvedValue(answer({ request: REQUEST, conversion: RESULT, error: null }));
    const page = deps();
    await followRunningConversion(page);
    expect(page.setLastConversion).toHaveBeenCalledWith(RESULT);
    expect(page.setShowConversionModal).not.toHaveBeenCalled();
    const picked = deps("/models/Other");
    await followRunningConversion(picked);
    expect(picked.setLastConversion).not.toHaveBeenCalled();
    const again = { ...deps(), showFinished: false };
    await followRunningConversion(again);
    expect(again.setLastConversion).not.toHaveBeenCalled();
  });

  it("does nothing when nothing was converted or the backend does not answer", async () => {
    const page = deps();
    status.mockResolvedValueOnce(answer(null)).mockRejectedValueOnce(new Error("offline"));
    await followRunningConversion(page);
    await followRunningConversion(page);
    expect(page.setLastConversion).not.toHaveBeenCalled();
    expect(page.setShowConversionModal).not.toHaveBeenCalled();
  });
});
