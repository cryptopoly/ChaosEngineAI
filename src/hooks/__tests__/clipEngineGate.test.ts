import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { SDCPP_STATUS } from "../../components/models/__tests__/fixtures";
import { makeVideoFamily, makeVideoVariant } from "../../components/models/__tests__/videoFixtures";
import { MLX_VIDEO_SUPPORTED_REPOS } from "../../features/video/videoStudioConstants";
import type { VideoModelVariant } from "../../types";
import { pass, renderHook, stubPage } from "./renderHook";

// B1714: on a Mac without the GPU runtime's packages, Generate refused a clip whose model runs on an engine of its own.
const NO_TORCHVISION = {
  activeEngine: "placeholder", realGenerationAvailable: false, message: "needs torchvision", missingDependencies: ["torchvision"],
};
const api = vi.hoisted(() => ({ variant: null as unknown, mlxReady: false, runs: 0 }));
const nothing = () => undefined;
const never = () => Promise.reject(new Error("not asked here"));

vi.mock("../../api", async (original) => ({
  ...(await original<Record<string, unknown>>()),
  generateVideo: () => { api.runs += 1; return Promise.reject(new Error("cancelled")); },
  getVideoCatalog: () => Promise.resolve({ families: [makeVideoFamily({}, [api.variant as VideoModelVariant])], latest: [] }),
  getVideoOutputs: () => Promise.resolve([]), getVideoDownloadStatus: () => Promise.resolve([]),
  getVideoRuntime: () => Promise.resolve(NO_TORCHVISION),
  getMlxVideoRuntime: () => Promise.resolve({ ...NO_TORCHVISION, realGenerationAvailable: api.mlxReady }),
  getGpuBundleStatus: never, getLtx2Status: never, getLtx2InstallStatus: never,
}));
vi.mock("../../api/sdcpp", () => ({ getSdcppStatus: () => Promise.resolve(SDCPP_STATUS), startSdcppInstall: vi.fn() }));

const { useVideoState } = await import("../useVideoState");

beforeEach(() => {
  vi.useFakeTimers();
  stubPage();
  Object.assign(window, { addEventListener: nothing, removeEventListener: nothing });
  api.runs = 0;
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const mlxVideoRepo = [...MLX_VIDEO_SUPPORTED_REPOS][0];
it.each([
  ["ltx-2-mlx", { runtime: "ltx-2-mlx (MLX native)" }, false, 1],
  ["mlx-video, ready", { repo: mlxVideoRepo }, true, 1],
  ["mlx-video, not ready", { repo: mlxVideoRepo }, false, 0],
  ["diffusers", {}, true, 0],
])("without the GPU runtime, a clip on %s", async (_name, over, mlxReady, runs) => {
  api.variant = makeVideoVariant({ availableLocally: true, hasLocalData: true, ...over });
  api.mlxReady = mlxReady;
  const errors: unknown[] = [];
  const hook = await renderHook(() => useVideoState(false, (error: unknown) => errors.push(error), nothing));
  await pass(0, () => void hook.now.refreshVideoData());
  await pass(0, () => hook.now.setVideoPrompt("a fox in the snow"));
  await pass(0, () => void hook.now.handleVideoGenerate());
  expect(api.runs).toBe(runs);
  expect(errors.includes(NO_TORCHVISION.message)).toBe(runs === 0);
  await hook.close();
});
