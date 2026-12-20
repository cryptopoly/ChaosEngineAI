/**
 * What the Variations panel's buttons do, mounted without a DOM: the edits it sends (pick_take, remove_takes, Undo),
 * the request the popover prices and Start sends, Compare on the two ticked takes, the large viewer's footer, Try
 * again, and Start doing nothing while the lead holds the project. The translations, the dialog's focus hook, the
 * lead's hold and the estimate are stand-ins.
 */
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import type { VariationRequest } from "../variationsLogic";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
vi.mock("../../../../hooks/useDialogFocus", () => ({ useDialogFocus: () => undefined }));
const hold = vi.hoisted(() => ({ value: null as string | null }));
vi.mock("../../lead/LeadHold", async (original) => ({ ...(await original<object>()), useLeadHold: () => hold.value }));
const asked = vi.hoisted(() => ({ requests: [] as (VariationRequest | null)[] }));
vi.mock("../useVariationEstimate", () => ({
  useVariationEstimate: (_projectId: string, _revision: number, request: VariationRequest | null) => {
    asked.requests.push(request);
    return { estimate: null, loading: false };
  },
}));

import { MediaViewer } from "../../MediaViewer";
import { TakeCompare } from "../../TakeCompare";
import { mountHook } from "../../__tests__/hookRunner";
import { MorePopover, type MorePopoverProps } from "../MorePopover";
import { MoreVariationsDialog } from "../MoreVariationsDialog";
import { ShotVariations, type ShotVariationsProps } from "../ShotVariations";
import { PlaceholderTile, VariationTile, type PlaceholderTileProps, type VariationTileProps } from "../VariationTile";
import { batch, fourTakes, project } from "./fixtures";

type El = ReactElement<Record<string, unknown>>;

function all(node: unknown, match: (el: El) => boolean, out: El[] = []): El[] {
  if (Array.isArray(node)) {
    node.forEach((child) => all(child, match, out));
    return out;
  }
  if (!isValidElement(node)) return out;
  const el = node as El;
  if (match(el)) out.push(el);
  all(el.props.children, match, out);
  return out;
}

function text(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(text).join("");
  return isValidElement(node) ? text((node as El).props.children as ReactNode) : "";
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));
const last = () => asked.requests[asked.requests.length - 1];
let projects = 0;

function mount(extra: Partial<ShotVariationsProps> = {}) {
  const shot = extra.shot ?? fourTakes();
  const p = extra.project ?? project([shot], [], `p${(projects += 1)}`);
  const story = {
    op: vi.fn(async () => true),
    startBatch: vi.fn(async () => true),
    undo: vi.fn(async () => true),
    batch: null,
    batchProgress: null,
    busy: false,
    ...(extra.story ?? {}),
  };
  asked.requests = [];
  const mounted = mountHook(() => ShotVariations({ projectId: p.id, project: p, shot, number: 1, onClose: vi.fn(), ...extra, story }) as El);
  const tree = () => mounted.now;
  return {
    story,
    rerender: () => mounted.rerender(),
    tile: (takeId: string) => all(tree(), (el) => el.type === VariationTile).find((el) => (el.props as unknown as VariationTileProps).tile.take.id === takeId)!.props as unknown as VariationTileProps,
    popover: () => all(tree(), (el) => el.type === MorePopover)[0]?.props as unknown as MorePopoverProps | undefined,
    button: (label: string) =>
      all(tree(), (el) => el.type === "button" && (text(el.props.children as ReactNode).trim() === label || el.props["aria-label"] === label))[0]?.props as
        { onClick: () => void; disabled?: boolean } | undefined,
    notice: () => text(all(tree(), (el) => el.props.className === "variations__notice")[0]?.props.children as ReactNode),
    find: (type: unknown) => all(tree(), (el) => el.type === type),
  };
}

describe("the panel's edits", () => {
  it("Use this puts the take in the film and says so", async () => {
    const panel = mount();
    panel.tile("t3").onUse();
    expect(panel.story.op).toHaveBeenCalledWith("pick_take", { shotId: "s1", takeId: "t3" });
    await flush();
    expect(panel.notice()).toBe("Picture 1, clip 2 is in the film now.");
  });

  const undoable = () => ({ ...project([fourTakes()], [], `p${(projects += 1)}`), undoStack: [1] }) as ReturnType<typeof project>;

  it("Discard takes one take out, and Undo brings it back", async () => {
    const panel = mount({ project: undoable(), story: { undo: vi.fn(async () => true) } as never });
    panel.tile("t3").onDiscard();
    expect(panel.story.op).toHaveBeenCalledWith("remove_takes", { shotId: "s1", takeIds: ["t3"] });
    await flush();
    expect(panel.notice()).toContain("Picture 1, clip 2 discarded.");
    panel.button("Undo")!.onClick();
    expect(panel.story.undo).toHaveBeenCalledTimes(1);
    await flush();
    expect(panel.notice()).toBe("Undone.");
  });

  it("hides the discard's Undo once another change is what Undo would take back (B1512)", async () => {
    const p = undoable();
    const panel = mount({ project: p });
    panel.tile("t3").onDiscard();
    await flush();
    await flush();
    expect(panel.button("Undo")).toBeDefined();
    Object.assign(p, { revision: 2 }); // a run's step: no new Undo entry, so Undo still takes the discard back
    panel.rerender();
    await flush();
    expect(panel.button("Undo")).toBeDefined();
    Object.assign(p, { revision: 3, undoStack: [1, 3] }); // the owner's own edit since
    panel.rerender();
    await flush();
    expect(panel.notice()).toContain("Picture 1, clip 2 discarded.");
    expect(panel.button("Undo")).toBeUndefined();
  });

  it("says Undone only when the Undo went through (B1512)", async () => {
    const panel = mount({ project: undoable(), story: { undo: vi.fn(async () => false) } as never });
    panel.tile("t3").onDiscard();
    await flush();
    panel.button("Undo")!.onClick();
    await flush();
    expect(panel.notice()).not.toContain("Undone.");
  });

  it("Discard the others takes out every take but the one in use", () => {
    const panel = mount();
    panel.button("Discard the others")!.onClick();
    expect(panel.story.op).toHaveBeenCalledWith("remove_takes", { shotId: "s1", takeIds: ["t2", "t3", "t4"] });
  });

  it("Compare opens on the two ticked takes", async () => {
    const panel = mount();
    expect(panel.button("Compare the two ticked")!.disabled).toBe(true);
    panel.tile("t2").onTick(true);
    await flush();
    panel.tile("t3").onTick(true);
    await flush();
    expect(panel.tile("t4").canTick).toBe(false);
    expect(panel.button("Compare the two ticked")!.disabled).toBe(false);
    panel.button("Compare the two ticked")!.onClick();
    await flush();
    expect(panel.find(TakeCompare)[0].props.pair).toEqual(["t2", "t3"]);
    // Compare calls them what the panel calls them, not "Take 2" and "Take 3".
    const nameOf = panel.find(TakeCompare)[0].props.nameOf as (takeId: string) => string;
    expect([nameOf("t2"), nameOf("t3"), nameOf("t4")]).toEqual(["Picture 2, clip 1", "Picture 1, clip 2", "Picture 3"]);
    // Its pick is the panel's Use this (B1512): the same edit, and the notice says so.
    const onPick = panel.find(TakeCompare)[0].props.onPick as (takeId: string) => Promise<boolean>;
    expect(await onPick("t3")).toBe(true);
    expect(panel.story.op).toHaveBeenCalledWith("pick_take", { shotId: "s1", takeId: "t3" });
    await flush();
    expect(panel.notice()).toBe("Picture 1, clip 2 is in the film now.");
  });

  it("opens a take large with its own footer: Use this and Discard act on that take", async () => {
    const panel = mount();
    panel.tile("t3").onOpen();
    await flush();
    const viewer = panel.find(MediaViewer)[0].props as { start: number; items: { takeId?: string }[]; takeActions: { activeTake: string; onUse: (id: string) => void } };
    expect(viewer.items[viewer.start].takeId).toBe("t3");
    expect(viewer.takeActions.activeTake).toBe("t1");
    viewer.takeActions.onUse("t3");
    expect(panel.story.op).toHaveBeenCalledWith("pick_take", { shotId: "s1", takeId: "t3" });
  });

  it("Make its clip makes the clip of a picture the film uses with none", () => {
    const panel = mount({ shot: fourTakes({ activeTake: "t4" }) });
    panel.button("Make its clip")!.onClick();
    expect(panel.story.startBatch).toHaveBeenCalledWith("clip", ["s1"]);
  });
});

describe("asking for more", () => {
  it("More pictures opens the popover with four, priced for four", async () => {
    const panel = mount();
    expect(panel.popover()).toBeUndefined();
    panel.button("More pictures")!.onClick();
    await flush();
    expect(panel.popover()).toMatchObject({ action: "more-stills", count: 4 });
    expect(last()).toEqual({ what: "more-stills", shotIds: ["s1"], count: 4, draft: false });
  });

  it("More clips on the row of the picture in use starts from the take in use", async () => {
    // t3 holds picture 1 too, newer than t1.
    const panel = mount({ shot: fourTakes({ activeTake: "t3" }) });
    panel.button("More clips from Picture 1")!.onClick();
    await flush();
    expect(last()).toMatchObject({ what: "more-clips", takeId: "t3" });
  });

  it("More clips on a picture's row starts from that picture", async () => {
    const panel = mount();
    panel.button("More clips from Picture 2")!.onClick();
    await flush();
    expect(panel.popover()).toMatchObject({ action: "more-clips", count: 2, source: "From Picture 2" });
    expect(last()).toMatchObject({ what: "more-clips", count: 2, takeId: "t2" });
  });

  it("a new count or size asks the time again, and Start sends exactly what was priced", async () => {
    const panel = mount({ start: { action: "more-clips", takeId: "t2" } });
    expect(last()).toEqual({ what: "more-clips", shotIds: ["s1"], count: 2, draft: false, takeId: "t2" });
    panel.popover()!.onCount(4);
    await flush();
    panel.popover()!.onDraft!(true);
    await flush();
    expect(last()).toEqual({ what: "more-clips", shotIds: ["s1"], count: 4, draft: true, takeId: "t2" });
    panel.popover()!.onStart();
    expect(panel.story.startBatch).toHaveBeenCalledWith("more-clips", ["s1"], false, true, { count: 4, takeId: "t2" });
    await flush();
    expect(panel.popover()).toBeUndefined();
    expect(panel.notice()).toBe("Started. The new variations show here as they are made.");
  });

  it("clears Started once the run has made them", async () => {
    const run = batch("more-stills", [{ state: "queued", variation: 1 }]);
    const panel = mount({ start: { action: "more-stills" }, story: { batch: run } as unknown as ShotVariationsProps["story"] });
    panel.popover()!.onStart();
    await flush();
    await flush();
    expect(panel.notice()).toBe("Started. The new variations show here as they are made.");
    (panel.story as { batch: unknown }).batch = { ...run, state: "done", results: [{ ...run.results[0], state: "done", takeId: "t9" }] };
    panel.rerender();
    await flush();
    expect(panel.notice()).toBe("");
  });

  it("says so when Start did not take, and keeps the popover", async () => {
    const panel = mount({ start: { action: "more-stills" }, story: { startBatch: vi.fn(async () => false) } as unknown as ShotVariationsProps["story"] });
    panel.popover()!.onStart();
    await flush();
    expect(panel.popover()?.failed).toBe("It did not start. Try again in a moment.");
  });

  it("does nothing on Start while the lead holds the project, and says why", () => {
    hold.value = "The lead is working on this project.";
    try {
      const panel = mount({ start: { action: "more-stills" } });
      expect(panel.popover()!.blocked).toBe("The lead is working on this project.");
      panel.popover()!.onStart();
      expect(panel.story.startBatch).not.toHaveBeenCalled();
      expect(panel.button("More pictures")!.disabled).toBe(true);
    } finally {
      hold.value = null;
    }
  });

  it("Try again on a step that did not render asks one more of the same, at the run's size", () => {
    const run = batch("more-clips", [{ state: "failed", variation: 1, code: "out-of-memory" }], { draft: true });
    const panel = mount({ story: { batch: run } as unknown as ShotVariationsProps["story"] });
    const place = panel.find(PlaceholderTile)[0].props as unknown as PlaceholderTileProps;
    place.onRetry!();
    expect(panel.story.startBatch).toHaveBeenCalledWith("more-clips", ["s1"], false, true, { count: 1 });
  });

  it("Try again starts from the picture and at the size the failed step recorded", () => {
    const step = { state: "failed" as const, variation: 2, code: "out-of-memory" as const, fromTake: "t2", draft: false };
    const run = batch("more-clips", [step], { draft: true });
    const panel = mount({ story: { batch: run } as unknown as ShotVariationsProps["story"] });
    (panel.find(PlaceholderTile)[0].props as unknown as PlaceholderTileProps).onRetry!();
    expect(panel.story.startBatch).toHaveBeenCalledWith("more-clips", ["s1"], false, false, { count: 1, takeId: "t2" });
  });
});

describe("runs waiting their turn", () => {
  it("show their steps as placeholders too, named as the run bar counts them", () => {
    const making = batch("more-stills", [{ shotId: "s2", state: "running", variation: 1 }]);
    const behind = batch("more-clips", [{ state: "queued", variation: 1 }, { state: "queued", variation: 2 }], { id: "b2", state: "queued" });
    const panel = mount({ story: { batch: making, waitingRuns: [behind] } as unknown as ShotVariationsProps["story"] });
    const places = panel.find(PlaceholderTile).map((el) => el.props as unknown as PlaceholderTileProps);
    expect(places.map((p) => [p.name, p.placeholder.state])).toEqual([["Clip 1 of 2", "queued"], ["Clip 2 of 2", "queued"]]);
  });
});

describe("the several-shots dialog", () => {
  it("switches between pictures and clips, and Start makes them for every shot it covers in one run", async () => {
    const a = fourTakes();
    const locked = { ...fourTakes(), id: "s2", locked: true };
    const c = { ...fourTakes(), id: "s3" };
    const startBatch = vi.fn(async () => true);
    const onClose = vi.fn();
    asked.requests = [];
    const mounted = mountHook(
      () => MoreVariationsDialog({ project: project([a, locked, c], [], "many"), shotIds: [], story: { startBatch, batch: null, busy: false }, onClose }) as El,
    );
    expect(last()).toEqual({ what: "more-stills", shotIds: ["s1", "s3"], count: 4, draft: null });
    const clips = all(mounted.now, (el) => el.type === "input" && el.props.name === "variations-many-what")[1];
    (clips.props.onChange as () => void)();
    await flush();
    expect(last()).toEqual({ what: "more-clips", shotIds: ["s1", "s3"], count: 2, draft: null });
    const popover = all(mounted.now, (el) => el.type === MorePopover)[0].props as unknown as MorePopoverProps;
    expect(popover.total).toBe(4);
    popover.onStart();
    expect(startBatch).toHaveBeenCalledWith("more-clips", ["s1", "s3"], false, null, { count: 2 });
    await flush();
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
