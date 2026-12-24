/** The page of each tab. Only the Dashboard comes with the app's first script; the others are files of their own. */
import type { ComponentType } from "react";
import type { TabId } from "../types";
import type { AppTabContext } from "./context";
import { DashboardView } from "./DashboardView";
import { withModelFolderNotice } from "./ModelFolderNotice";
import { isHomeStudioTab, HOME_STUDIO_ENABLED } from "../constants/features";

export type TabView = ComponentType<{ ctx: AppTabContext }>;

const models = () => import("./ModelsTabs");
const image = () => import("./ImageTabs");
const video = () => import("./VideoTabs");
const voice = () => import("./VoiceTabs");
const music = () => import("./MusicTabs");
const chat = () => import("./ChatTabs");
const benchmarks = () => import("./BenchmarkTabs");
const system = () => import("./SystemTabs");

/** Any id not listed shows the Dashboard. */
const TAB_FILES: Partial<Record<TabId, () => Promise<TabView>>> = {
  chat: async () => (await chat()).ChatView,
  "chat-compare": async () => (await chat()).CompareChatView,
  "html-challenge": async () => (await chat()).HtmlChallengeView,
  "chat-models": async () => withModelFolderNotice((await models()).ChatModelsView),
  conversion: async () => (await models()).ConversionView,
  settings: async () => (await system()).SettingsView,
  server: async () => (await system()).ServerView,
  finetuning: async () => (await system()).FineTuningView,
  "image-models": async () => withModelFolderNotice((await image()).ImageModelsView),
  "image-studio": async () => (await image()).ImageStudioView,
  "image-gallery": async () => (await image()).ImageGalleryView,
  "video-models": async () => withModelFolderNotice((await video()).VideoModelsView),
  "video-studio": async () => (await video()).VideoStudioView,
  "video-gallery": async () => (await video()).VideoGalleryView,
  "video-upscale": async () => (await video()).VideoUpscaleView,
  "voice-studio": async () => (await voice()).VoiceStudioView,
  "voice-models": async () => withModelFolderNotice((await voice()).VoiceModelsView),
  "voice-gallery": async () => (await voice()).VoiceLibraryView,
  "music-models": async () => withModelFolderNotice((await music()).MusicModelsView),
  "music-studio": async () => (await music()).MusicStudioView,
  "music-library": async () => (await music()).MusicLibraryView,
  storyboard: async () => (await import("./StoryboardView")).StoryboardView,
  benchmarks: async () => (await benchmarks()).BenchmarkRunView,
  "benchmark-history": async () => (await benchmarks()).BenchmarkHistoryView,
};

const loaded: Partial<Record<TabId, TabView>> = {};

/** The tab's page, or null while its file is not here yet. Music and Storyboard are the Dashboard while their flag is off. */
export function tabViewFor(tab: TabId, homeStudioEnabled: boolean = HOME_STUDIO_ENABLED): TabView | null {
  if (!TAB_FILES[tab] || (!homeStudioEnabled && isHomeStudioTab(tab))) return DashboardView;
  return loaded[tab] ?? null;
}

export async function loadTabView(tab: TabId): Promise<void> {
  const view = await TAB_FILES[tab]?.();
  if (view) loaded[tab] ??= view;  // the first one stays: another component in its place would start the page anew
}

/** Fetches the other tabs one after the other while the app is idle: opening one is at once, also with no network. */
export function loadTabsWhenIdle(): () => void {
  const rest = Object.keys(TAB_FILES) as TabId[];
  let stopped = false;
  const whenIdle = (run: () => void) => (window.requestIdleCallback ? window.requestIdleCallback(run) : window.setTimeout(run, 50));
  const next = () => {
    const tab = rest.shift();
    if (stopped || !tab) return;
    // One that fails is asked for again when it is opened, and says so there.
    void loadTabView(tab).catch(() => undefined).then(() => whenIdle(next));
  };
  whenIdle(next);
  return () => {
    stopped = true;
  };
}
