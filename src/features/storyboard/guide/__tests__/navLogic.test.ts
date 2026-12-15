import { describe, expect, it } from "vitest";
import type { StoryboardStage, StoryboardStageId, StoryboardStageStatus } from "../../../../types";
import { PROJECT_TABS } from "../../projectRoute";
import { firstStepNotDone, navItemId, navItems, neighbours, selectedNavItem, STAGE_TAB } from "../navLogic";
import { railStages } from "../stageLogic";

function stage(id: StoryboardStageId, status: StoryboardStageStatus = "not-started", extra: Partial<StoryboardStage> = {}): StoryboardStage {
  return { id, applies: true, optional: false, status, message: "", action: null, ...extra };
}

const IDS: StoryboardStageId[] = ["overview", "song", "style", "cast", "shots", "pictures", "clips", "lipsync", "timeline", "export"];

function rail(current: StoryboardStageId | null, statuses: Partial<Record<StoryboardStageId, StoryboardStageStatus>> = {}) {
  const stages = IDS.map((id) =>
    stage(id, statuses[id] ?? "not-started", id === "song" || id === "lipsync" ? { applies: false, optional: true } : id === "style" || id === "cast" ? { optional: true } : {}),
  );
  return railStages({ current, stages });
}

function songRail(current: StoryboardStageId | null) {
  return railStages({ current, stages: IDS.map((id) => stage(id)) });
}

describe("the project's step bar (the step flow)", () => {
  it("puts the eight steps in order, then the Board and the Editor", () => {
    expect(navItems(rail("shots")).map((item) => item.key)).toEqual([
      "stage-overview", "stage-style", "stage-cast", "stage-shots", "stage-pictures", "stage-clips", "stage-timeline", "stage-export",
      "freestyle", "editor",
    ]);
  });

  it("with a song, puts Song after Overview and Lip sync after Clips", () => {
    expect(navItems(songRail("song")).map((item) => item.key)).toEqual([
      "stage-overview", "stage-song", "stage-style", "stage-cast", "stage-shots", "stage-pictures", "stage-clips", "stage-lipsync",
      "stage-timeline", "stage-export", "freestyle", "editor",
    ]);
  });

  it("gives an Editor project (D0224) only the Editor, the Timeline and Export", () => {
    const items = navItems(rail("shots"), true);
    expect(items.map((item) => item.key)).toEqual(["editor", "timeline", "export"]);
    expect(selectedNavItem(items, "editor", null)?.key).toBe("editor");
    expect(selectedNavItem(items, "timeline", null)?.key).toBe("timeline");
  });

  it("keeps every step and view one click away", () => {
    const items = navItems(rail("shots"));
    for (const tab of PROJECT_TABS) expect(items.some((item) => item.tab === tab)).toBe(true);
    expect(items[items.length - 1]?.key).toBe("editor");
  });

  it("opens each step's own screen; Song and Lip sync work in Shots", () => {
    expect(STAGE_TAB).toEqual({
      overview: "overview", song: "shots", style: "style", cast: "cast", shots: "shots", pictures: "pictures", clips: "clips",
      lipsync: "shots", timeline: "timeline", export: "export",
    });
  });

  it("names the steps instead when there is no guide", () => {
    expect(navItems(null).map((item) => item.key)).toEqual([
      "overview", "style", "cast", "shots", "pictures", "clips", "timeline", "export", "freestyle", "editor",
    ]);
    expect(navItems(null).every((item) => item.kind === "tab")).toBe(true);
  });

  it("marks the step named after the screen, and the picked one when it opens this screen", () => {
    const items = navItems(songRail("clips"));
    expect(selectedNavItem(items, "pictures", null)?.key).toBe("stage-pictures");
    expect(selectedNavItem(items, "clips", null)?.key).toBe("stage-clips");
    expect(selectedNavItem(items, "shots", null)?.key).toBe("stage-shots");
    expect(selectedNavItem(items, "shots", "song")?.key).toBe("stage-song");
    expect(selectedNavItem(items, "shots", "lipsync")?.key).toBe("stage-lipsync");
    // A picked step on another screen does not move the mark.
    expect(selectedNavItem(items, "pictures", "timeline")?.key).toBe("stage-pictures");
  });

  it("marks the Board and the Editor on their own screens", () => {
    const items = navItems(rail("shots"));
    expect(selectedNavItem(items, "freestyle", null)?.key).toBe("freestyle");
    expect(selectedNavItem(items, "editor", null)?.key).toBe("editor");
    expect(selectedNavItem(navItems(null), "cast", null)?.key).toBe("cast");
  });

  it("gives Back and Next over the steps only", () => {
    const items = navItems(rail("shots"));
    const at = (key: string) => items.find((item) => item.key === key) ?? null;
    expect(neighbours(items, at("stage-overview"))).toEqual({ prev: null, next: at("stage-style") });
    expect(neighbours(items, at("stage-shots"))).toEqual({ prev: at("stage-cast"), next: at("stage-pictures") });
    expect(neighbours(items, at("stage-export"))).toEqual({ prev: at("stage-timeline"), next: null });
    expect(neighbours(items, at("freestyle"))).toEqual({ prev: null, next: null });
  });

  it("opens the first step not done for work by hand (Style on a new film, not Pictures)", () => {
    expect(firstStepNotDone(navItems(rail("style", { overview: "done" })))?.key).toBe("stage-style");
    expect(firstStepNotDone(navItems(rail("shots", { overview: "done", style: "done", cast: "done" })))?.key).toBe("stage-shots");
    const all = Object.fromEntries(IDS.map((id) => [id, "done"])) as Record<StoryboardStageId, StoryboardStageStatus>;
    expect(firstStepNotDone(navItems(rail(null, all)))).toBeNull();
  });

  it("gives each item an id for the tab panel's label", () => {
    expect(navItemId({ key: "stage-shots" })).toBe("project-nav-stage-shots");
  });
});
