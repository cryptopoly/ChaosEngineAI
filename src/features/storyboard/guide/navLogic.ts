/**
 * The project's step bar (the step flow, schema 4): the steps of the film in order (Overview, Style, Cast, Shots,
 * Pictures, Clips, Timeline, Export; a film cut to a song adds Song after Overview and Lip sync after Clips), then
 * the Board and the Editor, which are views outside the steps. Each step opens its own screen (Song and Lip sync work
 * in Shots, where the Song section is). Without the guide (an older backend, or while the project loads) the bar
 * names the steps and views instead. No React here so the rules are unit-tested directly.
 */
import type { StoryboardStageId } from "../../../types";
import { PROJECT_TABS, type ProjectTabId } from "../projectRoute";
import type { RailStage } from "./stageLogic";

/** The screen each step opens. Song and Lip sync work in Shots (its Song section). */
export const STAGE_TAB: Record<StoryboardStageId, ProjectTabId> = {
  overview: "overview",
  song: "shots",
  style: "style",
  cast: "cast",
  shots: "shots",
  pictures: "pictures",
  clips: "clips",
  lipsync: "shots",
  timeline: "timeline",
  export: "export",
};

export type NavItem =
  | { key: string; kind: "stage"; tab: ProjectTabId; rail: RailStage }
  | { key: string; kind: "tab"; tab: ProjectTabId };

/** The views outside the steps: the Board and the Editor, after the steps. */
export const VIEW_TABS: ReadonlySet<ProjectTabId> = new Set(["freestyle", "editor"]);

function tabItem(tab: ProjectTabId): NavItem {
  return { key: tab, kind: "tab", tab };
}

/**
 * The items of the bar, in order. `rail` is the step bar (null without a guide: the steps show by name);
 * `editorProject` (D0224) gives the Editor project's own short row.
 */
export function navItems(rail: RailStage[] | null, editorProject = false): NavItem[] {
  // D0224: a project made from "Edit my own files" has no steps: the Editor, the Timeline and Export.
  if (editorProject) return (["editor", "timeline", "export"] as const).map(tabItem);
  const steps: NavItem[] = rail
    ? rail.map((item) => ({ key: `stage-${item.stage.id}`, kind: "stage", tab: STAGE_TAB[item.stage.id], rail: item }))
    : PROJECT_TABS.filter((tab) => !VIEW_TABS.has(tab)).map(tabItem);
  return [...steps, tabItem("freestyle"), tabItem("editor")];
}

/**
 * The item shown as selected for the open screen: the step the user picked when it opens this screen; the Board or
 * the Editor on their own; otherwise the step named after the screen, else the current step when it works here, else
 * the first step of this screen that is not done yet, else its first step. Null when no item opens the screen.
 */
export function selectedNavItem(items: readonly NavItem[], tab: ProjectTabId, picked: StoryboardStageId | null): NavItem | null {
  const here = items.filter((item) => item.tab === tab);
  const stages = here.filter((item): item is Extract<NavItem, { kind: "stage" }> => item.kind === "stage");
  const own = here.find((item) => item.kind === "tab") ?? null;
  const chosen = stages.find((item) => item.rail.stage.id === picked);
  if (chosen) return chosen;
  if (own && (VIEW_TABS.has(tab) || stages.length === 0)) return own;
  return (
    stages.find((item) => item.rail.stage.id === tab) ??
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

/** The steps before and after the one in view on the bar (for the step line's Back and Next), skipping the views. */
export function neighbours(items: readonly NavItem[], selected: NavItem | null): { prev: NavItem | null; next: NavItem | null } {
  const steps = items.filter((item) => item.kind === "stage" || !VIEW_TABS.has(item.tab));
  const index = selected ? steps.findIndex((item) => item.key === selected.key) : -1;
  if (index < 0) return { prev: null, next: null };
  return { prev: steps[index - 1] ?? null, next: steps[index + 1] ?? null };
}

/** "Work by hand instead" on Overview: the first step after Overview that is not done (Style on a new film), or null. */
export function firstStepNotDone(items: readonly NavItem[]): Extract<NavItem, { kind: "stage" }> | null {
  return items.find((item): item is Extract<NavItem, { kind: "stage" }> =>
    item.kind === "stage" && item.rail.stage.id !== "overview" && item.rail.stage.status !== "done") ?? null;
}
