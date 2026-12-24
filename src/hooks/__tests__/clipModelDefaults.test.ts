import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { makeVideoFamily, makeVideoVariant } from "../../components/models/__tests__/videoFixtures";
import { DEFAULT_VIDEO_NEGATIVE_PROMPT } from "../videoStateDefaults";
import { pass, renderHook, stubPage } from "./renderHook";

const here = { availableLocally: true, hasLocalData: true };
const guided = makeVideoVariant({ ...here, id: "guided" });
const distilled = makeVideoVariant({ ...here, id: "distilled", fixedSteps: true, defaultDurationSeconds: 4, sizeStep: 32, frameStep: 17, frameOffset: 5 });
const READY = { activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", missingDependencies: [] };
const nothing = () => undefined;
const never = () => Promise.reject(new Error("not asked here"));

vi.mock("../../api", async (original) => ({
  ...(await original<Record<string, unknown>>()),
  getVideoCatalog: () => Promise.resolve({ families: [makeVideoFamily({}, [guided, distilled])], latest: [] }),
  getVideoOutputs: () => Promise.resolve([]), getVideoDownloadStatus: () => Promise.resolve([]),
  getVideoRuntime: () => Promise.resolve(READY), getMlxVideoRuntime: never, getGpuBundleStatus: never,
  getLtx2Status: never, getLtx2InstallStatus: never,
}));
vi.mock("../../api/sdcpp", () => ({ getSdcppStatus: never, startSdcppInstall: vi.fn() }));
const { useVideoState } = await import("../useVideoState");

beforeEach(() => {
  vi.useFakeTimers();
  stubPage();
  Object.assign(window, { addEventListener: nothing, removeEventListener: nothing });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("a model without guidance starts with no negative prompt, and with a length it can make", async () => {
  const hook = await renderHook(() => useVideoState(false, nothing, nothing));
  await pass(0, () => void hook.now.refreshVideoData());
  await pass(0, () => hook.now.setSelectedVideoModelId("guided"));
  expect(hook.now.videoNegativePrompt).toBe(DEFAULT_VIDEO_NEGATIVE_PROMPT);
  await pass(0, () => hook.now.setSelectedVideoModelId("distilled"));
  expect(hook.now.videoNegativePrompt).toBe("");
  expect(hook.now.videoNumFrames).toBe(90); // 17k + 5, for four seconds
  await pass(0, () => hook.now.setSelectedVideoModelId("guided"));
  expect(hook.now.videoNegativePrompt).toBe(DEFAULT_VIDEO_NEGATIVE_PROMPT);
  await hook.close();
});
