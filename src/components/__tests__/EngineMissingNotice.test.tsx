import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SdcppJob, SdcppStatus } from "../../api/sdcpp";
import { engineStatusText } from "../studio/engineText";
import { MFLUX_MISSING, SDCPP_INSTALLABLE, SDCPP_JOB, SDCPP_MISSING, SDCPP_STATUS } from "../models/__tests__/fixtures";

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
