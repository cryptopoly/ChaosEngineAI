import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SdcppJob, SdcppStatus } from "../../api/sdcpp";
import type { EngineMissing } from "../../types";
import { engineMissingText, engineStatusText } from "../studio/engineText";
import { mountHook } from "../../features/storyboard/__tests__/hookRunner";
import { MFLUX_MISSING, SDCPP_INSTALLABLE, SDCPP_JOB, SDCPP_MISSING, SDCPP_STATUS } from "../models/__tests__/fixtures";
import { liveText } from "../models/__tests__/liveText";

const api = {
  getSdcppStatus: vi.fn<() => Promise<SdcppStatus>>(),
  startSdcppInstall: vi.fn<() => Promise<SdcppStatus>>(),
  cancelSdcppInstall: vi.fn<() => Promise<SdcppStatus>>(),
  removeSdcpp: vi.fn<() => Promise<SdcppStatus>>(),
};
vi.mock("../../api/sdcpp", () => api);

const answer = (job: Partial<SdcppJob> = {}, over: Partial<SdcppStatus> = {}): SdcppStatus => ({ ...SDCPP_STATUS, ...over, job: { ...SDCPP_JOB, ...job } });
const RUNNING = answer({ phase: "downloading", running: true, bytesDone: 1e6, bytesTotal: 4e6 });
const DONE = answer({ phase: "done" }, { source: "installed", installed: true, installedBuild: 1278, path: "/home/me/.chaosengine/addons/sdcpp/sd" });
const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((match) => match[1]);

/** The one state of the app starts empty in every test. */
async function fresh() {
  vi.resetModules();
  const store = await import("../../hooks/useSdcppInstall");
  const notice = await import("../EngineMissingNotice");
  const Changes = () => <>{store.useSdcppChanges()}</>;
  return { store, ...notice, changes: () => Number(renderToStaticMarkup(<Changes />)) };
}

beforeEach(() => {
  vi.useFakeTimers();
  for (const call of Object.values(api)) call.mockReset();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the Install button where a model's engine is missing (D0297)", () => {
  it("names the size and the free space before the click, on every screen that shows the notice", async () => {
    const { store, EngineMissingNotice } = await fresh();
    expect(buttons(renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />))).toEqual([]); // not known yet
    api.startSdcppInstall.mockResolvedValue(answer());
    await store.installSdcpp();
    const html = renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />);
    expect(html).toContain("This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
    expect(html).toContain("Downloads 48.8 MB and needs 244 MB of free disk space.");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
  });

  it("gives the reason and no button where the app has no build for the computer", async () => {
    const { EngineMissingNotice } = await fresh();
    const reasons: Record<string, string> = {
      macTooOld: "needs macOS 26 or newer", macIntel: "only on Macs with Apple silicon", windowsArm: "Windows on ARM", linuxArm: "Linux on ARM",
      linuxTooOld: "glibc 2.39", noVulkanWindows: "graphics driver with Vulkan", noVulkanLinux: "libvulkan1", unsupported: "no ready-made build for this computer",
    };
    for (const [reasonCode, words] of Object.entries(reasons)) {
      const html = renderToStaticMarkup(<EngineMissingNotice gap={{ ...SDCPP_MISSING, reasonCode }} />);
      expect(html, reasonCode).toContain("which the app cannot install on this computer.");
      expect(html, reasonCode).toContain(words);
      expect(buttons(html), reasonCode).toEqual([]);
    }
  });

  it("says which build is there and does not start, with and without a build to install", async () => {
    const { store, EngineMissingNotice } = await fresh();
    api.startSdcppInstall.mockResolvedValueOnce(answer({}, { brokenOwnBuild: "/home/me/.chaosengine/bin/sd" }));
    await store.installSdcpp();
    for (const gap of [SDCPP_INSTALLABLE, SDCPP_MISSING]) {
      expect(renderToStaticMarkup(<EngineMissingNotice gap={gap} />)).toContain("Your own build in /home/me/.chaosengine/bin/sd does not start on this computer");
    }
    api.startSdcppInstall.mockResolvedValueOnce(answer({}, { unusedBuild: true, removable: true }));
    await store.installSdcpp();
    const html = renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />);
    expect(html).toContain("it is damaged or does not start on this computer. Install it again, or remove it.");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
  });

  it("says that the engine is too old for a model, with the button where an install helps", async () => {
    const { store, EngineMissingNotice } = await fresh();
    api.startSdcppInstall.mockResolvedValueOnce(answer({}, { source: "own", path: "/x/sd", ownBuildOutdated: 1213 }));
    await store.installSdcpp();
    const old = { build: 1213, minBuild: 1218 };
    const html = renderToStaticMarkup(<EngineMissingNotice gap={{ ...SDCPP_INSTALLABLE, ...old }} />);
    expect(html).toContain("This model needs stable-diffusion.cpp build 1218 or newer. The one in use is build 1213.");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
    expect(engineStatusText({ ...SDCPP_INSTALLABLE, ...old })).toBe("stable-diffusion.cpp is too old for this model");
    const noBuild = renderToStaticMarkup(<EngineMissingNotice gap={{ ...SDCPP_MISSING, ...old }} />);
    expect(noBuild).toContain("The one in use is build 1213. The ready-made build needs macOS 26 or newer.");
    expect(buttons(noBuild)).toEqual([]);
  });

  it("leaves the engines with a banner of their own to that banner", async () => {
    const { EngineMissingNotice } = await fresh();
    expect(renderToStaticMarkup(<EngineMissingNotice gap={MFLUX_MISSING} />)).toBe("");
    expect(renderToStaticMarkup(<EngineMissingNotice gap={null} />)).toBe("");
  });

  it("a row's details have the button for a model on the disk; for another one, only what a running or failed install needs", async () => {
    const { store, EngineMissingDetail } = await fresh();
    const detail = (installed: boolean) => renderToStaticMarkup(<EngineMissingDetail gap={SDCPP_INSTALLABLE} installed={installed} />);
    api.startSdcppInstall.mockResolvedValueOnce(answer());
    await store.installSdcpp();
    expect(buttons(detail(true))).toEqual(["Install (48.8 MB)"]);
    expect(detail(false)).toContain("The download also installs its stable-diffusion.cpp engine (48.8 MB, which needs 244 MB of free disk space).");
    expect(buttons(detail(false))).toEqual([]);
    api.startSdcppInstall.mockResolvedValueOnce(RUNNING);
    await store.installSdcpp();
    expect(detail(false)).toContain("Downloading: 1 MB of 4 MB");
    api.getSdcppStatus.mockResolvedValueOnce(answer({ phase: "error", errorCode: "network", error: "timed out" }));
    await vi.advanceTimersByTimeAsync(1000);
    expect(buttons(detail(false))).toEqual(["Try again (48.8 MB)"]);
  });

  it("a row larger than all the memory has no button for its engine: that would not make it run", async () => {
    const { store, EngineMissingDetail } = await fresh();
    api.startSdcppInstall.mockResolvedValueOnce(answer());
    await store.installSdcpp();
    const detail = (installed: boolean) => renderToStaticMarkup(<EngineMissingDetail gap={SDCPP_INSTALLABLE} installed={installed} tooLarge />);
    expect(detail(true)).toBe("");
    expect(buttons(detail(false))).toEqual([]);
  });
});

describe("what a screen reader is told", () => {
  it("the start, a failure and a cancel, politely, and never the figures, which change every second", async () => {
    const { store, EngineMissingNotice, EngineMissingDetail } = await fresh();
    const told = async (status: SdcppStatus) => {
      api.startSdcppInstall.mockResolvedValueOnce(status);
      await store.installSdcpp();
      const html = renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />);
      expect(html).not.toMatch(/role="alert"|aria-live/);
      return liveText(html);
    };
    const missing = "This model runs on the stable-diffusion.cpp engine, which is not installed yet.";
    expect(await told(answer())).toEqual([missing, ""]); // there before it says something
    for (const bytesDone of [1e6, 2e6]) expect(await told(answer({ phase: "downloading", running: true, bytesDone, bytesTotal: 4e6 }))).toEqual([missing, "Installing stable-diffusion.cpp."]);
    for (const phase of ["unpacking", "checking"] as const) expect(await told(answer({ phase, running: true }))).toEqual([missing, "Installing stable-diffusion.cpp."]);
    expect((await told(answer({ phase: "error", errorCode: "network", error: "timed out" })))[1]).toMatch(/^The download failed\..*timed out$/);
    expect((await told(answer({ phase: "cancelled" })))[1]).toMatch(/^The install was cancelled\./);
    expect(await told(DONE)).toEqual(["The stable-diffusion.cpp engine is installed. The app is checking it now…"]);
    expect(liveText(renderToStaticMarkup(<EngineMissingDetail gap={SDCPP_INSTALLABLE} installed />))).toEqual(["The stable-diffusion.cpp engine is installed. The app is checking it now…"]);
  });
});

describe("after the install, until the screen has read its data again", () => {
  async function installed() {
    const app = await fresh();
    api.startSdcppInstall.mockResolvedValueOnce(answer());
    await app.store.installSdcpp();
    api.getSdcppStatus.mockResolvedValue(DONE);
    api.startSdcppInstall.mockResolvedValueOnce(DONE);
    return app;
  }

  it("says that it is installed and being checked, with no button and no size", async () => {
    const { store, EngineMissingNotice, EngineMissingDetail } = await installed();
    await store.installSdcpp();
    for (const screen of [
      <EngineMissingNotice gap={SDCPP_INSTALLABLE} />,
      <EngineMissingNotice gap={SDCPP_INSTALLABLE} text="Klein runs on it, which is not installed yet." />,
      <EngineMissingDetail gap={SDCPP_INSTALLABLE} installed />,
      <EngineMissingDetail gap={SDCPP_INSTALLABLE} installed={false} />,
    ]) {
      const html = renderToStaticMarkup(screen);
      expect(html).toContain("The stable-diffusion.cpp engine is installed. The app is checking it now…");
      expect(html).not.toMatch(/not installed|Downloads|also installs/);
      expect(buttons(html)).toEqual([]);
    }
    expect(engineStatusText(SDCPP_INSTALLABLE, "checking")).toBe("stable-diffusion.cpp engine not ready yet");
  });

  it("gives the reason, and a way to check again, when the data read after the install still misses it", async () => {
    const { store, changes } = await installed();
    let gap = SDCPP_INSTALLABLE;
    const screen = mountHook(() => store.useSdcppCheck(gap));
    expect(screen.now).toBeNull();
    await store.installSdcpp();
    await vi.advanceTimersByTimeAsync(0);
    expect(screen.now).toBe("checking");
    expect(api.getSdcppStatus).not.toHaveBeenCalled();
    gap = { ...SDCPP_INSTALLABLE }; // the ready check answered, or the catalogue
    screen.rerender();
    expect(screen.now).toBe("still");
    expect(engineMissingText(gap, "still")).toBe("The stable-diffusion.cpp engine is installed, but the app still does not find it for this model. Check again, or restart the app.");
    expect(engineMissingText({ ...gap, build: 1213, minBuild: 1300 }, "still")).toContain("needs stable-diffusion.cpp build 1300 or newer");

    const before = changes();
    store.recheckSdcpp();
    await vi.advanceTimersByTimeAsync(0);
    expect(changes()).toBe(before + 1); // every screen reads its data again
    expect(screen.now).toBe("checking");
    screen.unmount();
  });

  it("asks what became of the program when it is still missed: one that no longer starts has its reason and the button again", async () => {
    const { store, EngineMissingNotice } = await installed();
    let gap = SDCPP_INSTALLABLE;
    const screen = mountHook(() => store.useSdcppCheck(gap));
    await store.installSdcpp();
    await vi.advanceTimersByTimeAsync(0);
    api.getSdcppStatus.mockResolvedValueOnce(answer({ phase: "done" }, { unusedBuild: true, removable: true }));
    gap = { ...SDCPP_INSTALLABLE };
    screen.rerender();
    await vi.advanceTimersByTimeAsync(0);
    expect(api.getSdcppStatus).toHaveBeenCalledTimes(1);
    expect(screen.now).toBeNull();
    const html = renderToStaticMarkup(<EngineMissingNotice gap={gap} />);
    expect(html).toContain("it is damaged or does not start on this computer. Install it again, or remove it.");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
    screen.unmount();
  });

  it("does not check for ever: a request that failed ends it too, also on a screen that is opened later", async () => {
    const { store } = await installed();
    const screen = mountHook(() => store.useSdcppCheck(SDCPP_INSTALLABLE));
    await store.installSdcpp();
    await vi.advanceTimersByTimeAsync(store.CHECK_LIMIT_MS - 1);
    expect(screen.now).toBe("checking");
    await vi.advanceTimersByTimeAsync(1);
    expect(screen.now).toBe("still");
    const later = mountHook(() => store.useSdcppCheck(SDCPP_INSTALLABLE));
    await vi.advanceTimersByTimeAsync(0);
    expect(later.now).toBe("still");
    screen.unmount();
    later.unmount();
  });

  it("is only about an install that helps: not an update, an own build that is too old, or a computer without a build", async () => {
    const { store } = await fresh();
    const check = async (over: Partial<SdcppStatus>, gap: EngineMissing = SDCPP_INSTALLABLE) => {
      api.startSdcppInstall.mockResolvedValueOnce(answer({}, over));
      await store.installSdcpp();
      const screen = mountHook(() => store.useSdcppCheck(gap));
      screen.unmount();
      return screen.now;
    };
    expect(await check({ source: "installed", installed: true, path: "/x/sd", updateAvailable: true })).toBeNull();
    expect(await check({ source: "own", path: "/y/sd", ownBuildOutdated: 1213 })).toBeNull();
    expect(await check({ source: "bundled", path: "/z/sd" }, SDCPP_MISSING)).toBeNull();
    expect(await check({ source: "own", path: "/y/sd" })).toBe("checking");
    expect(await check({ source: "own", path: "/y/sd" }, MFLUX_MISSING)).toBeNull();
  });
});

describe("one install for the whole app", () => {
  it("asks again only while the install runs, and tells the screens once when the program is there", async () => {
    const { store, changes } = await fresh();
    api.startSdcppInstall.mockResolvedValue(RUNNING);
    await store.installSdcpp();
    expect(changes()).toBe(0);
    api.getSdcppStatus.mockResolvedValueOnce(RUNNING).mockResolvedValue(DONE);
    await vi.advanceTimersByTimeAsync(1000);
    expect(changes()).toBe(0);
    await vi.advanceTimersByTimeAsync(1000);
    expect(changes()).toBe(1);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(api.getSdcppStatus).toHaveBeenCalledTimes(2);
    expect(changes()).toBe(1);
  });

  it("asks again when the window comes to the front, and follows an install that another window started", async () => {
    const [window, document] = [new EventTarget(), Object.assign(new EventTarget(), { visibilityState: "visible" })];
    vi.stubGlobal("window", window);
    vi.stubGlobal("document", document);
    const { store, changes, EngineMissingNotice } = await fresh();
    const show = () => renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />);
    const [first, second] = [store.subscribe(() => undefined), store.subscribe(() => undefined)];
    api.getSdcppStatus.mockResolvedValueOnce(answer());
    window.dispatchEvent(new Event("focus"));
    await vi.advanceTimersByTimeAsync(60_000);
    expect(api.getSdcppStatus).toHaveBeenCalledTimes(1); // nothing runs: no asking on its own
    expect(changes()).toBe(0);

    document.visibilityState = "hidden";
    document.dispatchEvent(new Event("visibilitychange"));
    expect(api.getSdcppStatus).toHaveBeenCalledTimes(1);
    api.getSdcppStatus.mockResolvedValueOnce(RUNNING).mockResolvedValue(DONE);
    document.visibilityState = "visible";
    document.dispatchEvent(new Event("visibilitychange"));
    await vi.advanceTimersByTimeAsync(0);
    expect(show()).toContain("Downloading: 1 MB of 4 MB");
    await vi.advanceTimersByTimeAsync(1000);
    expect(changes()).toBe(1);

    first();
    second();
    api.getSdcppStatus.mockClear();
    window.dispatchEvent(new Event("focus"));
    document.dispatchEvent(new Event("visibilitychange"));
    expect(api.getSdcppStatus).not.toHaveBeenCalled(); // no screen left that shows it
  });

  it("the first answer counts when the program is there: the lists may be older than another window's install", async () => {
    vi.stubGlobal("window", new EventTarget());
    vi.stubGlobal("document", Object.assign(new EventTarget(), { visibilityState: "visible" }));
    const { store, changes } = await fresh();
    store.subscribe(() => undefined);
    api.getSdcppStatus.mockResolvedValue(DONE);
    window.dispatchEvent(new Event("focus"));
    await vi.advanceTimersByTimeAsync(0);
    expect(changes()).toBe(1);
  });

  it("drops an answer that was asked for before a click", async () => {
    const { store, EngineMissingNotice } = await fresh();
    const show = () => buttons(renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />));
    api.startSdcppInstall.mockResolvedValue(RUNNING);
    await store.installSdcpp();
    let late: (status: SdcppStatus) => void = () => undefined;
    api.getSdcppStatus.mockReturnValueOnce(new Promise((resolve) => { late = resolve; })).mockResolvedValue(RUNNING);
    await vi.advanceTimersByTimeAsync(1000);
    await store.installSdcpp(); // clicked again meanwhile, on another screen
    late(answer());
    await vi.advanceTimersByTimeAsync(0);
    expect(show()).toEqual(["Cancel"]);
  });

  it("says why a start failed, to the screen and to the Download that asked for it", async () => {
    const { store, EngineMissingNotice } = await fresh();
    api.startSdcppInstall.mockResolvedValueOnce(answer());
    await store.installSdcpp();
    api.startSdcppInstall.mockRejectedValue(new Error("The backend is busy"));
    await expect(store.installSdcpp()).rejects.toThrow("The backend is busy");
    expect(renderToStaticMarkup(<EngineMissingNotice gap={SDCPP_INSTALLABLE} />)).toContain("The backend is busy");
  });
});
