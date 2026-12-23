/** A busy backend does not answer an estimate in time: each hook asks again, instead of staying unknown until the project changes. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useFullSizeTime } from "../flow/export/useFullSizeTime";
import { useFlowEstimates } from "../flow/pictures/useFlowEstimates";
import { useProjectEstimate } from "../useProjectEstimate";
import { useShotEstimates } from "../useShotEstimates";
import { useVariationEstimate } from "../variations/useVariationEstimate";
import { mountHook } from "./hookRunner";

const asked = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../api", () => ({ estimateStoryboardBatch: asked }));

const PRICE = { seconds: 60, clipSeconds: 60, basis: "measured", missing: [] };

/** The hook, what it says without an answer, and with one; `asks`: its requests a go. */
const HOOKS: [string, () => unknown, unknown, unknown, number][] = [
  ["useProjectEstimate", () => useProjectEstimate("p1", 1, ["s1"], true), null, PRICE, 1],
  ["useShotEstimates", () => useShotEstimates("p1", 1, "s1", ["clip", "both"], true), { clip: null, both: null }, { clip: PRICE, both: PRICE }, 2],
  ["useVariationEstimate", () => useVariationEstimate("p1", 1, { what: "more-stills", shotIds: ["s1"] } as never), { estimate: null, loading: false }, { estimate: PRICE, loading: false }, 1],
  ["useFlowEstimates", () => useFlowEstimates("p1", 1, { picture: { what: "still", shotIds: ["s1"] }, full: null }), { picture: null, full: null }, { picture: PRICE, full: null }, 1],
  ["useFullSizeTime", () => useFullSizeTime("p1", 1, ["s1"]), null, { seconds: 60, measured: true }, 1],
];

beforeEach(() => {
  vi.useFakeTimers();
  asked.mockReset();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it.each(HOOKS)("%s asks again after a request that failed, until it is answered", async (_name, hook, unknown, known, asks) => {
  asked.mockRejectedValue(new Error("Request timed out after 30s"));
  const mounted = mountHook(hook);
  await vi.advanceTimersByTimeAsync(1000);
  expect(mounted.now).toEqual(unknown);
  asked.mockResolvedValue(PRICE);
  await vi.advanceTimersByTimeAsync(5000);
  expect(mounted.now).toEqual(known);
  await vi.advanceTimersByTimeAsync(600_000);
  expect(asked).toHaveBeenCalledTimes(2 * asks); // answered: not asked again
  mounted.unmount();
});

it("asks again only for the figure that failed", async () => {
  asked.mockResolvedValueOnce(PRICE).mockRejectedValueOnce(new Error("no answer")).mockResolvedValue(PRICE);
  const mounted = mountHook(() => useShotEstimates("p1", 1, "s1", ["clip", "both"], true));
  await vi.advanceTimersByTimeAsync(1000);
  expect(mounted.now).toEqual({ clip: PRICE, both: null });
  await vi.advanceTimersByTimeAsync(5000);
  expect(mounted.now).toEqual({ clip: PRICE, both: PRICE });
  expect(asked.mock.calls.map(([, body]) => body.what)).toEqual(["clip", "both", "both"]);
  mounted.unmount();
});

it("does not ask while the page is out of view or closed", async () => {
  asked.mockRejectedValue(new Error("no answer"));
  const page = { visibilityState: "hidden" };
  vi.stubGlobal("document", page);
  const mounted = mountHook(() => useProjectEstimate("p1", 1, ["s1"], true));
  await vi.advanceTimersByTimeAsync(600_000);
  expect(asked).toHaveBeenCalledTimes(1);
  page.visibilityState = "visible";
  await vi.advanceTimersByTimeAsync(5000);
  expect(asked).toHaveBeenCalledTimes(2);
  mounted.unmount();
  await vi.advanceTimersByTimeAsync(600_000);
  expect(asked).toHaveBeenCalledTimes(2);
});
