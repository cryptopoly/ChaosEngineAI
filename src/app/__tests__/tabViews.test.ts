import { afterEach, describe, expect, it, vi } from "vitest";
import { loadTabsWhenIdle, loadTabView, tabViewFor } from "../tabViews";
import { DashboardView } from "../DashboardView";
import { MusicStudioView } from "../MusicTabs";
import { StoryboardView, videoFitSource } from "../StoryboardView";
import { ServerView } from "../SystemTabs";
import { tabs } from "../../constants";
import { HOME_STUDIO_TABS } from "../../constants/features";

afterEach(() => vi.unstubAllGlobals());

describe("the tabs' files", () => {
  it("has the Dashboard at once, and another tab once it was loaded", async () => {
    expect(tabViewFor("dashboard")).toBe(DashboardView);
    expect(tabViewFor("server")).toBeNull();
    await loadTabView("server");
    expect(tabViewFor("server")).toBe(ServerView);
  });

  it("sends Music and Storyboard ids to the dashboard when passed false (the default is on)", async () => {
    for (const tab of HOME_STUDIO_TABS) {
      expect(tabViewFor(tab, false)).toBe(DashboardView);
      expect(tabViewFor(tab, true)).not.toBe(DashboardView);
    }
    await loadTabView("music-studio");
    await loadTabView("storyboard");
    expect(tabViewFor("music-studio", true)).toBe(MusicStudioView);
    expect(tabViewFor("storyboard", true)).toBe(StoryboardView);
  });

  it("fetches every other tab while the app is idle", async () => {
    vi.stubGlobal("window", { requestIdleCallback: (run: () => void) => queueMicrotask(run) });
    loadTabsWhenIdle();
    await vi.waitFor(() => expect(tabs.filter((tab) => !tabViewFor(tab.id))).toEqual([]), { timeout: 60_000 });
  }, 60_000);

  it("fetches nothing more once it was told to stop", () => {
    const idle: Array<() => void> = [];
    vi.stubGlobal("window", { requestIdleCallback: (run: () => void) => idle.push(run) });
    const stop = loadTabsWhenIdle();
    stop();
    idle[0]();
    expect(idle).toHaveLength(1);
  });
});

describe("the Projects fit source's device (B1537)", () => {
  const ctx = (device: string | null, expectedDevice: string | null) =>
    ({
      videoState: { videoRuntimeStatus: { device, expectedDevice, deviceMemoryGb: 24 }, installedVideoVariants: [] },
      workspace: { runtime: { residentModelGb: null } },
    }) as unknown as Parameters<typeof videoFitSource>[0];

  it("uses the backend's expected device before a model loads, never a guess from the browser", () => {
    expect(videoFitSource(ctx(null, "cuda")).device).toBe("cuda");
    expect(videoFitSource(ctx("mps", "cuda")).device).toBe("mps");
    expect(videoFitSource(ctx(null, null)).device).toBeNull();
  });
});
