/** A busy backend does not answer an estimate in time: each hook asks again, instead of staying unknown until the project changes. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useFullSizeTime } from "../flow/export/useFullSizeTime";
import { useFlowEstimates } from "../flow/pictures/useFlowEstimates";
import { useCandidateJob } from "../flow/style/useCandidateJob";
import { FilmAdviceContext, type AdvisedModel } from "../FilmModelAdvice";
import { useProjectEstimate } from "../useProjectEstimate";
import { useShotEstimates } from "../useShotEstimates";
import { useVariationEstimate } from "../variations/useVariationEstimate";
import { mountHook } from "./hookRunner";

const asked = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../api", () => ({ estimateStoryboardBatch: asked, requestStoryboardCandidates: vi.fn() }));
vi.mock("../flow/style/candidatesApi", () => ({ priceCandidates: asked, listCandidateJobs: async () => [], getCandidateJob: vi.fn(), cancelCandidateJob: vi.fn() }));

const film = (imageModel: string | null = null) => ({ project: { defaults: { imageModel } }, reload: async () => undefined }) as never;
const styleFilm = film();
const PRICE = { seconds: 60, clipSeconds: 60, basis: "measured", missing: [] };

/** The hook at a revision, what it says without an answer, and with one; `asks`: its requests a go. */
const HOOKS: [string, (revision: number) => unknown, unknown, unknown, number][] = [
  ["useProjectEstimate", (rev) => useProjectEstimate("p1", rev, ["s1"], true), null, PRICE, 1],
  ["useShotEstimates", (rev) => useShotEstimates("p1", rev, "s1", ["clip", "both"], true), { clip: null, both: null }, { clip: PRICE, both: PRICE }, 2],
  ["useVariationEstimate", (rev) => useVariationEstimate("p1", rev, { what: "more-stills", shotIds: ["s1"] } as never), { estimate: null, loading: false }, { estimate: PRICE, loading: false }, 1],
  ["useFlowEstimates", (rev) => useFlowEstimates("p1", rev, { picture: { what: "still", shotIds: ["s1"] }, full: null }), { picture: null, full: null }, { picture: PRICE, full: null }, 1],
  ["useCandidateJob", (rev) => useCandidateJob(styleFilm, "p1", "r_style", rev).price, null, PRICE, 1],
  ["useFullSizeTime", (rev) => useFullSizeTime("p1", rev, ["s1"]), null, { seconds: 60, measured: true }, 1],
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
  const mounted = mountHook(() => hook(1));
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

it("Style and Cast read their price again when the film's picture model changes, and when another one can run", async () => {
  asked.mockResolvedValue({ missing: ["No image model is installed."] });
  const advice = (FilmAdviceContext as unknown as { _currentValue: { image: AdvisedModel[]; video: AdvisedModel[] } });
  const before = advice._currentValue;
  let story = film("gone");
  const mounted = mountHook(() => useCandidateJob(story, "p1", "r_style", 4));
  try {
    await vi.advanceTimersByTimeAsync(1000);
    expect(mounted.now.noModel).toBe(true);
    asked.mockResolvedValue(PRICE);
    story = film("klein"); // chosen in another window
    mounted.rerender();
    await vi.advanceTimersByTimeAsync(1000);
    expect([mounted.now.noModel, asked.mock.calls.length]).toEqual([false, 2]);
    const rows = (...ready: string[]) => ({ video: [], image: ["klein", "qwen"].map((id) => ({ id, name: id, availableLocally: ready.includes(id) })) });
    for (const [ready, calls] of [[["klein"], 3], [["klein"], 3], [["klein", "qwen"], 4]] as const) {
      advice._currentValue = rows(...ready); // read again after a download, with the same models or one more
      mounted.rerender();
      await vi.advanceTimersByTimeAsync(1000);
      expect(asked).toHaveBeenCalledTimes(calls);
    }
  } finally {
    advice._currentValue = before;
    mounted.unmount();
  }
});

it.each(HOOKS)("%s: a late answer does not take the place of a newer one", async (_name, hook, _unknown, known, asks) => {
  const late: ((value: unknown) => void)[] = [];
  asked.mockImplementation(() => new Promise((resolve) => { late.push(resolve); }));
  let revision = 1;
  const mounted = mountHook(() => hook(revision));
  await vi.advanceTimersByTimeAsync(1000);
  expect(late).toHaveLength(asks);
  revision = 2;
  asked.mockResolvedValue(PRICE);
  mounted.rerender();
  await vi.advanceTimersByTimeAsync(1000);
  expect(mounted.now).toEqual(known);
  late.forEach((answer) => answer({ ...PRICE, seconds: 7, clipSeconds: 7 }));
  await vi.advanceTimersByTimeAsync(1000);
  expect(mounted.now).toEqual(known);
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
