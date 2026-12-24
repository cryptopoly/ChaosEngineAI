import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SDCPP_STATUS, makeImageFamily, makeImageVariant } from "../../components/models/__tests__/fixtures";
import { makeVideoFamily, makeVideoVariant } from "../../components/models/__tests__/videoFixtures";
import { LOOK_AGAIN_MS } from "../useLookAgain";
import { pass, renderHook, stubPage } from "./renderHook";

// M9: with its dialog put away the page is in use while a picture or clip run goes on. What the two state hooks keep
// to then, and the engine that is looked for once more (an update repairs it in the background).
const READY = { activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", missingDependencies: [] };
const image = makeImageVariant({ availableLocally: true, hasLocalData: true });
const video = makeVideoVariant({ availableLocally: true, hasLocalData: true });
const api = vi.hoisted(() => ({
  runs: [] as { asked: Record<string, unknown>; fail: (why: string) => void }[],
  cancels: [] as unknown[],
  engineReads: 0,
}));
const run = vi.hoisted(() => (asked: Record<string, unknown>) =>
  new Promise((_, reject) => api.runs.push({ asked, fail: (why) => reject(new Error(why)) })));
const missing = vi.hoisted(() => () => {
  api.engineReads += 1;
  return Promise.resolve({ supported: true, installed: false });
});
const cancel = vi.hoisted(() => (runId: unknown) => {
  api.cancels.push(runId);
  return Promise.resolve({ cancelled: true });
});
const nothing = () => undefined;

vi.mock("../../api", async (original) => ({
  ...(await original<Record<string, unknown>>()),
  generateImage: run, generateVideo: run, cancelImageGeneration: cancel, cancelVideoGeneration: cancel,
  getImageCatalog: () => Promise.resolve({ families: [makeImageFamily({}, [image])], latest: [] }),
  getVideoCatalog: () => Promise.resolve({ families: [makeVideoFamily({}, [video])], latest: [] }),
  getImageOutputs: () => Promise.resolve([]), getVideoOutputs: () => Promise.resolve([]),
  getImageDownloadStatus: () => Promise.resolve([]), getVideoDownloadStatus: () => Promise.resolve([]),
  getImageRuntime: () => Promise.resolve(READY), getVideoRuntime: () => Promise.resolve(READY),
  unloadImageModel: () => Promise.resolve(READY), unloadVideoModel: () => Promise.resolve(READY),
  getMlxVideoRuntime: () => Promise.reject(new Error("not asked here")), getGpuBundleStatus: () => Promise.reject(new Error("not asked here")),
  getMfluxStatus: missing, getLtx2Status: missing,
  getMfluxInstallStatus: () => Promise.resolve({ phase: "idle", done: false }), getLtx2InstallStatus: () => Promise.resolve({ phase: "idle", done: false }),
}));
vi.mock("../../api/sdcpp", () => ({ getSdcppStatus: () => Promise.resolve(SDCPP_STATUS), startSdcppInstall: vi.fn() }));

const { useImageState } = await import("../useImageState");
const { useVideoState } = await import("../useVideoState");

const HOOKS = {
  image: async () => {
    const hook = await renderHook(() => useImageState(false, nothing, nothing));
    await pass(0, () => void hook.now.refreshImageData());
    await pass(0, () => hook.now.setImagePrompt("a lighthouse"));
    return {
      start: () => void hook.now.submitImageGeneration(),
      cancel: () => void hook.now.handleCancelImageGeneration(),
      unload: () => void hook.now.handleUnloadImageModel(),
      busy: () => [hook.now.imageBusy, hook.now.imageBusyLabel],
      retry: () => hook.now.imageGenerationRunInfo?.retry?.(),
      fixSeed: (seed: string) => { hook.now.setImageUseRandomSeed(false); hook.now.setImageSeedInput(seed); },
      typeSeed: (seed: string) => hook.now.setImageSeedInput(seed),
      seed: () => hook.now.imageSeedInput,
      lookForEngine: () => void hook.now.mfluxInstall.refreshMfluxStatus(),
      close: hook.close,
    };
  },
  video: async () => {
    const hook = await renderHook(() => useVideoState(false, nothing, nothing));
    await pass(0, () => void hook.now.refreshVideoData());
    await pass(0, () => hook.now.setVideoPrompt("a lighthouse"));
    return {
      start: () => void hook.now.handleVideoGenerate(),
      cancel: () => void hook.now.handleCancelVideoGeneration(),
      unload: () => void hook.now.handleUnloadVideoModel(),
      busy: () => [hook.now.videoBusy, hook.now.videoBusyLabel],
      retry: () => hook.now.videoGenerationRunInfo?.retry?.(),
      fixSeed: (seed: string) => { hook.now.setVideoUseRandomSeed(false); hook.now.setVideoSeedInput(seed); },
      typeSeed: (seed: string) => hook.now.setVideoSeedInput(seed),
      seed: () => hook.now.videoSeedInput,
      lookForEngine: () => void hook.now.ltx2Install.refreshLtx2Status(),
      close: hook.close,
    };
  },
};

describe.each(["image", "video"] as const)("a %s run while the page is in use", (kind) => {
  let studio: Awaited<ReturnType<(typeof HOOKS)["image"]>>;
  beforeEach(async () => {
    vi.useFakeTimers();
    stubPage();
    Object.assign(window, { addEventListener: nothing, removeEventListener: nothing });
    api.runs.length = 0;
    api.cancels.length = 0;
    api.engineReads = 0;
    studio = await HOOKS[kind]();
  });
  afterEach(async () => {
    await studio.close();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("stays busy when an unload that ended meanwhile took the label away: no second run starts", async () => {
    await pass(0, studio.start);
    expect(studio.busy()[0]).toBe(true);
    await pass(0, studio.unload);
    expect(studio.busy()).toEqual([true, null]);
    await pass(0, () => api.runs[0].fail("cancelled"));
    expect(studio.busy()).toEqual([false, null]);
  });

  it("every run has an id of its own, and Cancel names the run at work (IMG-02)", async () => {
    await pass(0, studio.start);
    await pass(0, studio.cancel);
    await pass(0, () => api.runs[0].fail("cancelled"));
    await pass(0, studio.start);
    await pass(0, studio.cancel);
    const ids = api.runs.map((one) => one.asked.runId);
    expect(ids[0]).toMatch(/^[0-9a-f]{32}$/);
    expect(ids[1]).not.toBe(ids[0]);
    expect(api.cancels).toEqual(ids);
    await pass(0, () => api.runs[1].fail("cancelled"));
  });

  it("Try again asks for the seed of the run that failed and leaves one typed since alone", async () => {
    await pass(0, () => studio.fixSeed("7"));
    await pass(0, studio.start);
    await pass(0, () => studio.typeSeed("99"));
    await pass(0, () => api.runs[0].fail("not enough memory"));
    await pass(0, studio.retry);
    expect(api.runs.map((one) => one.asked.seed)).toEqual([7, 7]);
    expect(studio.seed()).toBe("99");
    await pass(0, () => api.runs[1].fail("cancelled"));
  });

  it("the engine that reads as missing is looked for once more", async () => {
    await pass(0, studio.lookForEngine);
    expect(api.engineReads).toBe(1);
    await pass(LOOK_AGAIN_MS);
    expect(api.engineReads).toBe(2);
    await pass(2 * LOOK_AGAIN_MS);
    expect(api.engineReads).toBe(2);
  });
});
