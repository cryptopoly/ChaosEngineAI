/**
 * The project's one navigation row (D0178, D0230): Overview, the Board, the stages of the stage rail, then the
 * Editor. Each stage opens its own tab (the same one whatever the stage's button does now), so every tab stays one
 * click away; the cast is the first stage, so it has no item of its own. Without the guide (an older backend, or
 * while the project loads) the row names the tabs instead. No React here so the rules are unit-tested directly.
 */
import type { StoryboardStageId } from "../../../types";
import { PROJECT_TABS, type ProjectTabId } from "../projectRoute";
import type { RailStage } from "./stageLogic";

/** The tab each stage opens. Song, Shots and Lip sync work in Plan; `look` is the Cast stage; Check and Export share Export. */
export const STAGE_TAB: Record<StoryboardStageId, ProjectTabId> = {
  song: "plan",
  look: "cast",
  shots: "plan",
  drafts: "storyboard",
  final: "storyboard",
  lipsync: "plan",
  sound: "mixer",
  check: "export",
  export: "export",
};

export type NavItem =
  | { key: string; kind: "stage"; tab: ProjectTabId; rail: RailStage }
  | { key: string; kind: "tab"; tab: ProjectTabId };

/** The tabs that are places, not stages: Overview and the Board first, the Editor last. */
const END_TABS: ReadonlySet<ProjectTabId> = new Set(["overview", "freestyle", "editor"]);

function tabItem(tab: ProjectTabId): NavItem {
  return { key: tab, kind: "tab", tab };
}

/**
 * The items of the row, in order. `rail` is the stage rail (null without a guide: the middle tabs show by name);
 * `editorProject` (D0224) gives the Editor project's own short row.
 */
export function navItems(rail: RailStage[] | null, editorProject = false): NavItem[] {
  // D0224: a project made from "Edit my own files" has no stages: the Editor, the Mixer and Export.
  if (editorProject) return (["editor", "mixer", "export"] as const).map(tabItem);
  const middle: NavItem[] = rail
    ? rail.map((item) => ({ key: `stage-${item.stage.id}`, kind: "stage", tab: STAGE_TAB[item.stage.id], rail: item }))
    : PROJECT_TABS.filter((tab) => !END_TABS.has(tab)).map(tabItem);
  return [tabItem("overview"), tabItem("freestyle"), ...middle, tabItem("editor")];
}

/**
 * The item shown as selected for the open tab: the stage the user picked when it opens this tab; Overview, the
 * Board or the Editor on their own tabs; otherwise the current stage when it works here, else the first stage of this
 * tab that is not done yet, else its first stage. Null when no item opens the tab.
 */
export function selectedNavItem(items: readonly NavItem[], tab: ProjectTabId, picked: StoryboardStageId | null): NavItem | null {
  const here = items.filter((item) => item.tab === tab);
  const stages = here.filter((item): item is Extract<NavItem, { kind: "stage" }> => item.kind === "stage");
  const own = here.find((item) => item.kind === "tab") ?? null;
  const chosen = stages.find((item) => item.rail.stage.id === picked);
  if (chosen) return chosen;
  if (own && (END_TABS.has(tab) || stages.length === 0)) return own;
  return (
    stages.find((item) => item.rail.current) ??
    stages.find((item) => item.rail.look !== "done" && item.rail.look !== "skipped") ??
    stages[0] ??
    own
  );
}

/** The DOM id of an item, for `aria-labelledby` on the tab panel. */
export function navItemId(item: Pick<NavItem, "key">): string {
  return `project-nav-${item.key}`;
}
