/**
 * Where the Projects entry opens (D-65): the project list, or one project on one of its steps (the step flow, schema
 * 4: Overview, Style, Cast, Shots, Pictures, Clips, Timeline, Export) or views (the Board, S-M2, whose id is
 * `freestyle` because old routes may hold the retired id `board`; the Editor). Tab ids from before the step flow
 * (`plan`, `storyboard`, `mixer`) are read as their steps (`LEGACY_PROJECT_TABS`). The route
 * lives in local storage so the sidebar entry reopens where the user left off, and each project remembers
 * its own last tab. Anything that sends the user into a project (a gallery's "Use in storyboard", an old tab
 * id) writes the route first and then moves to the "storyboard" tab; an already open view hears the change
 * through a window event. The old single "open project" key is read once and migrated. Projects started from the
 * Music video template are remembered here too, so their stage rail leads with the Song stage.
 */
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { getStoryboardShotTemplates } from "../../api/storyboardPlan";
import type { StoryboardProject } from "../../types";

export const PROJECT_TABS = ["overview", "style", "cast", "shots", "pictures", "clips", "timeline", "export", "freestyle", "editor"] as const;
export type ProjectTabId = (typeof PROJECT_TABS)[number];

/** Tab ids from before the step flow, and the step each one opens now. */
export const LEGACY_PROJECT_TABS = { plan: "shots", storyboard: "pictures", mixer: "timeline" } as const satisfies Record<string, ProjectTabId>;
export type LegacyProjectTabId = keyof typeof LEGACY_PROJECT_TABS;

/** A tab id, old or new, as the step or view it opens now; null for anything else. */
export function normalizeProjectTab(value: unknown): ProjectTabId | null {
  if (isProjectTab(value)) return value;
  if (typeof value === "string" && Object.prototype.hasOwnProperty.call(LEGACY_PROJECT_TABS, value)) {
    return LEGACY_PROJECT_TABS[value as LegacyProjectTabId];
  }
  return null;
}

export interface ProjectRoute {
  /** The open project, or null for the list. */
  projectId: string | null;
  /** The tab of the open project (its remembered tab when not given). */
  tab: ProjectTabId;
  /** Last tab per project id. */
  lastTabs: Record<string, ProjectTabId>;
  /** The tab is only the fallback (no tab asked, none remembered here): the project opens on its own `flow.step`
   * once it loads (review m17). */
  resume?: boolean;
}

export const ROUTE_KEY = "chaos.storyboard.route";
/** Before D-65: the id of the project the Board and Mixer worked on. */
export const LEGACY_OPEN_KEY = "chaos.storyboard.openProject";
export const ROUTE_EVENT = "chaos:storyboard-route";
/** At most this many projects keep a remembered tab. */
const LAST_TABS_KEEP = 50;

export function isProjectTab(value: unknown): value is ProjectTabId {
  return typeof value === "string" && (PROJECT_TABS as readonly string[]).includes(value);
}

const EMPTY: ProjectRoute = { projectId: null, tab: "overview", lastTabs: {} };

/** A stored value made safe: unknown tabs, ids and shapes fall back to the list. */
export function parseRoute(raw: string | null, legacyOpenId: string | null = null): ProjectRoute {
  let parsed: unknown = null;
  try {
    parsed = raw ? JSON.parse(raw) : null;
  } catch {
    parsed = null;
  }
  if (!parsed || typeof parsed !== "object") {
    // The old key held only the project the Board showed: open it on its Pictures step (the old Storyboard tab).
    return legacyOpenId ? { projectId: legacyOpenId, tab: "pictures", lastTabs: { [legacyOpenId]: "pictures" } } : { ...EMPTY };
  }
  const value = parsed as Record<string, unknown>;
  const lastTabs: Record<string, ProjectTabId> = {};
  if (value.lastTabs && typeof value.lastTabs === "object") {
    for (const [id, tab] of Object.entries(value.lastTabs as Record<string, unknown>)) {
      const step = normalizeProjectTab(tab);
      if (id && step) lastTabs[id] = step;
    }
  }
  const projectId = typeof value.projectId === "string" && value.projectId ? value.projectId : null;
  const tab = normalizeProjectTab(value.tab) ?? ((projectId && lastTabs[projectId]) || "overview");
  return { projectId, tab, lastTabs, ...(projectId && value.resume === true ? { resume: true } : {}) };
}

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function readRoute(): ProjectRoute {
  const store = storage();
  if (!store) return { ...EMPTY };
  try {
    const raw = store.getItem(ROUTE_KEY);
    const legacy = raw ? null : store.getItem(LEGACY_OPEN_KEY);
    const route = parseRoute(raw, legacy || null);
    if (!raw && legacy) {
      store.setItem(ROUTE_KEY, JSON.stringify(route));
      store.removeItem(LEGACY_OPEN_KEY);
    }
    return route;
  } catch {
    return { ...EMPTY };
  }
}

export function writeRoute(route: ProjectRoute): void {
  const store = storage();
  try {
    store?.setItem(ROUTE_KEY, JSON.stringify(route));
  } catch {
    // storage unavailable: the route is simply not remembered
  }
  if (typeof window !== "undefined") window.dispatchEvent(new Event(ROUTE_EVENT));
}

/** The route after opening `projectId` (null: the list) on `tab`, or on the project's remembered tab. */
export function routeWith(current: ProjectRoute, projectId: string | null, tab?: ProjectTabId | LegacyProjectTabId): ProjectRoute {
  if (!projectId) return { projectId: null, tab: current.tab, lastTabs: current.lastTabs };
  const asked = normalizeProjectTab(tab) ?? current.lastTabs[projectId] ?? null;
  const nextTab = asked ?? "overview";
  const lastTabs = { ...current.lastTabs };
  delete lastTabs[projectId];
  lastTabs[projectId] = nextTab; // most recent last
  const ids = Object.keys(lastTabs);
  for (const id of ids.slice(0, Math.max(0, ids.length - LAST_TABS_KEEP))) delete lastTabs[id];
  return { projectId, tab: nextTab, lastTabs, ...(asked ? {} : { resume: true }) };
}

/**
 * Open a project on a tab (or the list with `projectId` null) the next time the Projects view shows, or now
 * when it already shows. The caller then moves the app to the "storyboard" tab.
 */
export function openProjectAt(projectId: string | null, tab?: ProjectTabId | LegacyProjectTabId): void {
  writeRoute(routeWith(readRoute(), projectId, tab));
}

/** A request that keeps the open project but picks the tab, or the list when no project was open. */
export function openLastProjectAt(tab: ProjectTabId | LegacyProjectTabId): void {
  const current = readRoute();
  writeRoute(current.projectId ? routeWith(current, current.projectId, tab) : current);
}

/** A navigation's route: an explicit project (null: the list), or a tab of the last open project. */
export function applyStoryboardNavigation(request: { projectId?: string | null; tab?: ProjectTabId | LegacyProjectTabId }): void {
  if (request.projectId !== undefined) openProjectAt(request.projectId, request.tab);
  else if (request.tab) openLastProjectAt(request.tab);
}

/** Kept for one release for callers that still name only a project: opens it on its remembered tab. */
export function readOpenProjectId(): string | null {
  return readRoute().projectId;
}

export function writeOpenProjectId(id: string | null): void {
  openProjectAt(id);
}

/** D0224: a project made from "Edit my own files" shows only these tabs; the others open the Editor. */
export const EDITOR_PROJECT_TABS: readonly ProjectTabId[] = ["editor", "timeline", "export"];

/** The tab a project actually shows: an Editor project opens the Editor in place of a tab it does not show. */
export function shownTab(project: { editor?: boolean } | null | undefined, tab: ProjectTabId): ProjectTabId {
  return project?.editor && !EDITOR_PROJECT_TABS.includes(tab) ? "editor" : tab;
}

// ---- projects started as a music video (audit change 9) ----
export const MUSIC_VIDEO_KEY = "chaos.storyboard.musicVideos";
/** At most this many project ids are remembered as music videos. */
const MUSIC_VIDEO_KEEP = 200;

function readMusicVideos(): string[] {
  try {
    const parsed: unknown = JSON.parse(storage()?.getItem(MUSIC_VIDEO_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === "string" && id.length > 0) : [];
  } catch {
    return [];
  }
}

/** A project made from the Music video template: its stage rail shows and leads with the Song stage. */
export function markMusicVideo(projectId: string): void {
  const ids = readMusicVideos().filter((id) => id !== projectId);
  ids.push(projectId);
  try {
    storage()?.setItem(MUSIC_VIDEO_KEY, JSON.stringify(ids.slice(-MUSIC_VIDEO_KEEP)));
  } catch {
    // not remembered: the rail shows the Song stage once a song is attached
  }
}

export function isMusicVideo(projectId: string | null | undefined): boolean {
  return Boolean(projectId) && readMusicVideos().includes(projectId as string);
}

/**
 * Whether the film's shot list is a music video's (ST-2): picked on Overview, or what Automatic reads from the brief
 * ("a music video for my song"). The project itself says so, so its Song stage shows on any computer and however the
 * film was started. Automatic's answer is the backend's, asked again only when the brief changes.
 */
export function useMusicVideoList(project: Pick<StoryboardProject, "id" | "plan" | "song"> | null | undefined): boolean {
  const pick = project?.plan?.template ?? "auto";
  const brief = project?.plan?.brief?.trim() ?? "";
  const ask = project && pick === "auto" && brief && !project.song ? project.id : null;
  const [automatic, setAutomatic] = useState(false);
  useEffect(() => {
    if (!ask) {
      setAutomatic(false);
      return;
    }
    let live = true;
    getStoryboardShotTemplates(ask)
      .then((info) => live && setAutomatic(info.used === "music-video"))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [ask, brief]);
  return pick === "music-video" || automatic;
}

const MusicVideoListContext = createContext(false);
/** The shell gives its answer to the steps under it. */
export const MusicVideoListProvider = MusicVideoListContext.Provider;
export const useIsMusicVideoList = (): boolean => useContext(MusicVideoListContext);

// ---- the open project's name, for the page header ----
const names = new Map<string, string>();

/** The shell reports the name once the project loads, so the page header can show it. */
export function setProjectName(projectId: string, name: string): void {
  if (names.get(projectId) === name) return;
  names.set(projectId, name);
  if (typeof window !== "undefined") window.dispatchEvent(new Event(ROUTE_EVENT));
}

export function projectName(projectId: string | null): string | null {
  return projectId ? (names.get(projectId) ?? null) : null;
}

// ---- reload lands back in Projects ----
const LAST_TAB_KEY = "chaos.app.lastTab";

/** Whether the app was on the Projects entry when it was last closed or reloaded. */
export function readReopenProjects(): boolean {
  try {
    return window.localStorage.getItem(LAST_TAB_KEY) === "storyboard";
  } catch {
    return false;
  }
}

export function writeLastAppTab(tab: string): void {
  try {
    window.localStorage.setItem(LAST_TAB_KEY, tab);
  } catch {
    // not remembered
  }
}

/** The stored route, kept in step with writes from anywhere in the app. */
export function useProjectRoute(): [ProjectRoute, (projectId: string | null, tab?: ProjectTabId | LegacyProjectTabId) => void] {
  const [route, setRoute] = useState<ProjectRoute>(() => readRoute());
  useEffect(() => {
    const sync = () => setRoute(readRoute());
    window.addEventListener(ROUTE_EVENT, sync);
    return () => window.removeEventListener(ROUTE_EVENT, sync);
  }, []);
  const go = useCallback((projectId: string | null, tab?: ProjectTabId | LegacyProjectTabId) => openProjectAt(projectId, tab), []);
  return [route, go];
}
