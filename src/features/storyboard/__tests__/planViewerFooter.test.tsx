/**
 * The Shots page's picture shown large asks for more, as the shot card's does (shot variations): its footer's More
 * clips from this picture and More pictures open the Variations panel with the count ready, and close the viewer
 * first, so the panel is not opened under it.
 */
import { isValidElement, type ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardShot, StoryboardTake } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, options: Record<string, unknown> = {}) => String(options.defaultValue ?? key) }),
}));

import { MediaViewer, viewerFooterActions, type ViewerTakeActions } from "../MediaViewer";
import { OpenLarge } from "../OpenLarge";
import { planTakeActions } from "../PlanShotRow";
import { mountHook } from "./hookRunner";

type El = ReactElement<Record<string, unknown>>;

function find(node: unknown, type: unknown): El | null {
  if (Array.isArray(node)) {
    for (const child of node) {
      const hit = find(child, type);
      if (hit) return hit;
    }
    return null;
  }
  if (!isValidElement(node)) return null;
  const el = node as El;
  return el.type === type ? el : find(el.props.children, type);
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function take(id: string, still: boolean, clip: boolean): StoryboardTake {
  return {
    id, still: still ? `media/s/${id}/still.png` : null, clip: clip ? `media/s/${id}/clip.mp4` : null,
    hashes: { still: still ? `${id}s` : null, clip: clip ? `${id}c` : null }, settings: {}, measuredSeconds: 2, createdAt: 0, origin: "batch", basis: "x",
  } as StoryboardTake;
}

function shot(extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id: "s1", order: 0, title: "", status: "done", stillPrompt: "A lighthouse", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1,
    takes: [take("t1", true, true), take("t2", true, false)], activeTake: "t1", transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  } as StoryboardShot;
}

describe("the Shots page's picture shown large", () => {
  it("offers Use this, More clips from this picture, More pictures and Discard, and opens the panel ready", () => {
    const story = { op: vi.fn(async () => true), busy: false };
    const onVariations = vi.fn();
    const actions = planTakeActions(shot(), story, onVariations, null);
    expect(viewerFooterActions({ takeId: "t1", hasStill: true }, actions)).toEqual(["in-film", "more-clips", "more-pictures"]);
    expect(viewerFooterActions({ takeId: "t2", hasStill: true }, actions)).toEqual(["use", "more-clips", "more-pictures", "discard"]);
    actions.onMoreClips?.("t2");
    expect(onVariations).toHaveBeenLastCalledWith({ action: "more-clips", takeId: "t2" });
    actions.onMorePictures?.();
    expect(onVariations).toHaveBeenLastCalledWith({ action: "more-stills" });
    actions.onUse?.("t2");
    expect(story.op).toHaveBeenCalledWith("pick_take", { shotId: "s1", takeId: "t2" });
    actions.onDiscard?.("t2");
    expect(story.op).toHaveBeenCalledWith("remove_takes", { shotId: "s1", takeIds: ["t2"] });
  });

  it("names no picture for a shot that continues the last one, offers no more pictures there, and passes why making is off", () => {
    const onVariations = vi.fn();
    const actions = planTakeActions(shot({ startFrom: "previous-shot" }), { op: vi.fn(async () => true), busy: true }, onVariations, "The lead is working.");
    expect(actions.fromPicture).toBe(false);
    actions.onMoreClips?.("t2");
    expect(onVariations).toHaveBeenLastCalledWith({ action: "more-clips" });
    expect(actions.onMorePictures).toBeUndefined();
    expect(actions.makeOff).toBe("The lead is working.");
    expect(actions.disabled).toBe(true);
  });

  it("closes the viewer before More clips or More pictures opens the panel", async () => {
    const onMoreClips = vi.fn();
    const onMorePictures = vi.fn();
    const takeActions: ViewerTakeActions = { activeTake: "t1", onMoreClips, onMorePictures, fromPicture: true };
    const items = [{ rel: "media/s/t1/still.png", kind: "still" as const, label: "Shot 1 · Take 1", takeId: "t1", hasStill: true }];
    const mounted = mountHook(() => OpenLarge({ projectId: "p", items, label: "Open shot 1 large", takeActions, children: null }) as El);
    expect(find(mounted.now, MediaViewer)).toBeNull();
    (find(mounted.now, "button")!.props.onClick as () => void)();
    await flush();
    const viewer = find(mounted.now, MediaViewer)!;
    (viewer.props.takeActions as ViewerTakeActions).onMoreClips?.("t1");
    await flush();
    expect(onMoreClips).toHaveBeenCalledWith("t1");
    expect(find(mounted.now, MediaViewer)).toBeNull();
    (find(mounted.now, "button")!.props.onClick as () => void)();
    await flush();
    (find(mounted.now, MediaViewer)!.props.takeActions as ViewerTakeActions).onMorePictures?.();
    await flush();
    expect(onMorePictures).toHaveBeenCalledTimes(1);
    expect(find(mounted.now, MediaViewer)).toBeNull();
  });
});
