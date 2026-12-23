/**
 * An install of stable-diffusion.cpp (or its removal) changes what every one of these answers: which model can run, what
 * Automatic takes, the times and the memory. Each hook asks again then, without a change of the film (D0297).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SDCPP_JOB, SDCPP_STATUS } from "../../../components/models/__tests__/fixtures";
import { installSdcpp } from "../../../hooks/useSdcppInstall";
import { useImageUpscale, type ImageUpscaleDeps } from "../../../hooks/useImageUpscale";
import { useFullSizeTime } from "../flow/export/useFullSizeTime";
import { useFilmTimes } from "../flow/overview/useFilmTimes";
import { useFlowEstimates } from "../flow/pictures/useFlowEstimates";
import { useRestTimes } from "../flow/rest/RestDialog";
import { useCandidateJob } from "../flow/style/useCandidateJob";
import { useLeadReady } from "../lead/useLeadReady";
import { useProjectEstimate } from "../useProjectEstimate";
import { useShotEstimates } from "../useShotEstimates";
import { useStillModels } from "../useStillModels";
import { useVariationEstimate } from "../variations/useVariationEstimate";
import { mountHook } from "./hookRunner";

const asked = vi.hoisted(() => vi.fn((_what?: unknown) => Promise.resolve({})));
const install = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../../api/sdcpp", () => ({ startSdcppInstall: install }));
vi.mock("../../../api", () => ({
  estimateStoryboardBatch: asked, estimateMusicRun: vi.fn(), getImageUpscaleStatus: () => asked().then(() => ({ model: { repo: "k/sr" } })),
  getImageRuntime: vi.fn(), upscaleImage: vi.fn(), requestStoryboardCandidates: vi.fn(),
}));
vi.mock("../../../api/storyboard", () => ({ getStoryboardStillModels: asked }));
vi.mock("../../../api/storyboardLead", () => ({ fetchLeadReady: asked }));
vi.mock("../flow/style/candidatesApi", () => ({ priceCandidates: asked, listCandidateJobs: () => Promise.resolve({ jobs: [] }), getCandidateJob: vi.fn(), cancelCandidateJob: vi.fn() }));

const none = { ...SDCPP_STATUS, job: SDCPP_JOB };
const there = { ...none, source: "installed" as const, installed: true, path: "/x/sd" };
const story = { project: { id: "p1", revision: 1, defaults: {} } } as never;

const HOOKS: Record<string, () => unknown> = {
  useLeadReady: () => useLeadReady("p1", "k", true),
  useStillModels: () => useStillModels(1280, 720),
  useProjectEstimate: () => useProjectEstimate("p1", 1, ["s1"], true),
  useShotEstimates: () => useShotEstimates("p1", 1, "s1", ["clip"], true),
  useVariationEstimate: () => useVariationEstimate("p1", 1, { shotIds: ["s1"] } as never),
  useFlowEstimates: () => useFlowEstimates("p1", 1, { make: { what: "still" } as never }),
  useFullSizeTime: () => useFullSizeTime("p1", 1, ["s1"]),
  useFilmTimes: () => useFilmTimes("p1", 1, ["s1"], { shots: null, loading: false }, null),
  useRestTimes: () => useRestTimes([{ step: "pictures", work: { kind: "pictures", shotIds: ["s1"] } }], { id: "p1", revision: 1 } as never, null, false, asked as never),
  useCandidateJob: () => useCandidateJob(story, "p1", "ref", 4),
};

beforeEach(async () => {
  vi.useFakeTimers();
  install.mockResolvedValue(none);
  await installSdcpp(); // nothing is installed
  asked.mockClear();
});
afterEach(() => vi.useRealTimers());

async function installed() {
  install.mockResolvedValue(there);
  await installSdcpp();
  await vi.advanceTimersByTimeAsync(1000); // the estimates wait a moment before they ask
}

describe("what a film shows after an install of stable-diffusion.cpp", () => {
  it.each(Object.entries(HOOKS))("%s asks again", async (_name, hook) => {
    const mounted = mountHook(hook);
    await vi.advanceTimersByTimeAsync(1000);
    const before = asked.mock.calls.length;
    expect(before).toBeGreaterThan(0);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(asked).toHaveBeenCalledTimes(before);
    await installed();
    expect(asked).toHaveBeenCalledTimes(before * 2);
    mounted.unmount();
  });

  it("the upscaler's dialog asks again while it is open", async () => {
    const deps = { activeImageDownloads: {} } as unknown as ImageUpscaleDeps;
    const mounted = mountHook(() => useImageUpscale(deps));
    (mounted.now as { openUpscale: () => void }).openUpscale();
    await vi.advanceTimersByTimeAsync(0);
    expect(asked).toHaveBeenCalledTimes(1);
    await installed();
    expect(asked).toHaveBeenCalledTimes(2);
    mounted.unmount();
  });
});
