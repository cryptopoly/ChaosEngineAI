import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SDCPP_STATUS } from "../../components/models/__tests__/fixtures";
import { pass, renderHook, stubPage } from "./renderHook";

// Both catalogues are read on opening, after a download, after an install and while the engine warms up, so two reads
// can be under way at once. The slower one may be the older one.
type Answer = { families: unknown[]; latest: unknown[] };
const asked = vi.hoisted(() => ({ image: [] as ((answer: Answer) => void)[], video: [] as ((answer: Answer) => void)[] }));
const never = vi.hoisted(() => () => Promise.reject(new Error("not asked here")));

vi.mock("../../api", async (original) => ({
  ...(await original<Record<string, unknown>>()),
  getImageCatalog: () => new Promise((resolve) => asked.image.push(resolve)),
  getVideoCatalog: () => new Promise((resolve) => asked.video.push(resolve)),
  getImageOutputs: () => Promise.resolve([]), getVideoOutputs: () => Promise.resolve([]),
  getImageDownloadStatus: () => Promise.resolve([]), getVideoDownloadStatus: () => Promise.resolve([]),
  getImageRuntime: never, getVideoRuntime: never, getMlxVideoRuntime: never, getGpuBundleStatus: never,
}));
vi.mock("../../api/sdcpp", () => ({
  getSdcppStatus: () => Promise.resolve(SDCPP_STATUS),
  startSdcppInstall: () => Promise.resolve({ ...SDCPP_STATUS, source: "installed", path: "/sd-cli", installed: true }),
}));

const { useImageState } = await import("../useImageState");
const { useVideoState } = await import("../useVideoState");
const { recheckSdcpp } = await import("../useSdcppInstall");

const answer = (name: string): Answer => ({ families: [{ id: name, name, variants: [] }], latest: [] });
const nothing = () => undefined;

const HOOKS = {
  image: async () => {
    const hook = await renderHook(() => useImageState(false, nothing, nothing));
    return { read: () => void hook.now.refreshImageData(), shown: () => hook.now.imageCatalog.map((f) => f.name), close: hook.close };
  },
  video: async () => {
    const hook = await renderHook(() => useVideoState(false, nothing, nothing));
    return { read: () => void hook.now.refreshVideoData(), shown: () => hook.now.videoCatalog.map((f) => f.name), close: hook.close };
  },
};

describe.each(["image", "video"] as const)("the %s catalogue while two reads are under way", (kind) => {
  let screen: Awaited<ReturnType<(typeof HOOKS)["image"]>>;
  beforeEach(async () => {
    vi.useFakeTimers();
    stubPage();
    Object.assign(window, { addEventListener: nothing, removeEventListener: nothing });
    screen = await HOOKS[kind]();
    asked[kind].length = 0;
  });
  afterEach(async () => {
    await screen.close();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("an older answer that arrives late does not replace the newer one; one that arrives first shows until then", async () => {
    await pass(0, () => { screen.read(); screen.read(); screen.read(); });
    const [first, second, third] = asked[kind];
    await pass(0, () => first(answer("first")));
    expect(screen.shown()).toEqual(["first"]);
    await pass(0, () => third(answer("third")));
    await pass(0, () => second(answer("second")));
    expect(screen.shown()).toEqual(["third"]);
  });

  it("an answer that was asked for before the engine came is not shown: it still misses the engine", async () => {
    await pass(0, () => { screen.read(); screen.read(); });
    const [opened, before] = asked[kind];
    await pass(0, () => opened(answer("on the screen")));
    await pass(0, recheckSdcpp); // the program in use changed: every screen reads its data again
    const after = asked[kind][2];
    await pass(0, () => before(answer("without the engine")));
    expect(screen.shown()).toEqual(["on the screen"]);
    await pass(0, () => after(answer("with the engine")));
    expect(screen.shown()).toEqual(["with the engine"]);
  });

  it("on a cold start the first answer shows, also when the program was found meanwhile", async () => {
    await pass(0, screen.read);
    await pass(0, recheckSdcpp);
    await pass(0, () => asked[kind][0](answer("first")));
    expect(screen.shown()).toEqual(["first"]);
  });
});
