import { describe, expect, it } from "vitest";
import { tabViewFor } from "../tabViews";
import { MusicStudioView } from "../MusicTabs";
import { StoryboardView, videoFitSource } from "../StoryboardView";
import { DashboardView } from "../SystemTabs";
import { HOME_STUDIO_TABS } from "../../constants/features";

describe("tabViewFor and the home studio flag", () => {
  it("sends Music and Storyboard ids to the dashboard when passed false (the default is on)", () => {
    for (const tab of HOME_STUDIO_TABS) {
      expect(tabViewFor(tab, false)).toBe(DashboardView);
    }
    expect(tabViewFor("music-studio")).not.toBe(DashboardView);
  });

  it("renders the placeholder views when the flag is on", () => {
    expect(tabViewFor("music-studio", true)).toBe(MusicStudioView);
    expect(tabViewFor("storyboard", true)).toBe(StoryboardView);
    for (const tab of HOME_STUDIO_TABS) {
      expect(tabViewFor(tab, true)).not.toBe(DashboardView);
    }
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
