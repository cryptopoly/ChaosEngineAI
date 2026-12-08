import { describe, expect, it } from "vitest";
import type { StoryboardStage, StoryboardStageId, StoryboardStageStatus } from "../../../../types";
import { PROJECT_TABS } from "../../projectRoute";
import { navItemId, navItems, selectedNavItem, STAGE_TAB } from "../navLogic";
import { railStages } from "../stageLogic";

function stage(id: StoryboardStageId, status: StoryboardStageStatus = "not-started", extra: Partial<StoryboardStage> = {}): StoryboardStage {
  return { id, applies: true, optional: false, status, message: "", action: null, ...extra };
}

function rail(current: StoryboardStageId | null, statuses: Partial<Record<StoryboardStageId, StoryboardStageStatus>> = {}) {
  const ids: StoryboardStageId[] = ["song", "look", "shots", "drafts", "final", "lipsync", "sound", "check", "export"];
  const stages = ids.map((id) =>
    stage(id, statuses[id] ?? "not-started", id === "song" || id === "lipsync" ? { applies: false, optional: true } : id === "look" || id === "sound" ? { optional: true } : {}),
  );
  return railStages({ current, stages });
}

const TABS = ["overview", "plan", "cast", "storyboard", "mixer", "export"] as const;

describe("the project's navigation row (D0178)", () => {
  it("puts Overview first, the stages in order, then the Editor and Cast", () => {
    const items = navItems(rail("shots"), TABS);
    expect(items.map((item) => item.key)).toEqual([
      "overview", "stage-look", "stage-shots", "stage-drafts", "stage-final", "stage-sound", "stage-check", "stage-export", "editor", "cast",
    ]);
  });

  it("gives an Editor project (D0224) only the Editor, the Mixer and Export", () => {
    const items = navItems(rail("shots"), TABS, true);
    expect(items.map((item) => item.key)).toEqual(["editor", "mixer", "export"]);
    expect(selectedNavItem(items, "editor", null)?.key).toBe("editor");
    expect(selectedNavItem(items, "mixer", null)?.key).toBe("mixer");
  });

  it("keeps every tab one click away", () => {
    const items = navItems(rail("shots"), [...TABS, "freestyle"]);
    for (const tab of PROJECT_TABS) expect(items.some((item) => item.tab === tab)).toBe(true);
    expect(items[items.length - 1]?.key).toBe("freestyle");
  });

  it("opens each stage's own tab", () => {
    expect(STAGE_TAB).toMatchObject({ shots: "plan", drafts: "storyboard", final: "storyboard", sound: "mixer", check: "export", export: "export", look: "cast" });
  });

  it("names the tabs instead when there is no guide", () => {
    expect(navItems(null, TABS).map((item) => item.key)).toEqual(["overview", "plan", "storyboard", "mixer", "export", "editor", "cast"]);
    expect(navItems(null, TABS).every((item) => item.kind === "tab")).toBe(true);
  });

  it("marks the picked stage, else the current one on its tab, else the first one not done", () => {
    const items = navItems(rail("final", { shots: "done", drafts: "done" }), TABS);
    expect(selectedNavItem(items, "storyboard", null)?.key).toBe("stage-final");
    expect(selectedNavItem(items, "storyboard", "drafts")?.key).toBe("stage-drafts");
    // A picked stage on another tab does not move the mark.
    expect(selectedNavItem(items, "storyboard", "sound")?.key).toBe("stage-final");
    expect(selectedNavItem(items, "export", null)?.key).toBe("stage-check");
    expect(selectedNavItem(items, "plan", null)?.key).toBe("stage-shots");
  });

  it("marks Overview and Cast on their own tabs, even with a stage that opens Cast", () => {
    const items = navItems(rail("look"), TABS);
    expect(selectedNavItem(items, "overview", null)?.key).toBe("overview");
    expect(selectedNavItem(items, "cast", null)?.key).toBe("cast");
    expect(selectedNavItem(items, "cast", "look")?.key).toBe("stage-look");
  });

  it("gives each item an id for the tab panel's label", () => {
    expect(navItemId({ key: "stage-shots" })).toBe("project-nav-stage-shots");
  });
});
