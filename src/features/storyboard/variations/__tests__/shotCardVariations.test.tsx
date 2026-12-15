/**
 * Variations on the shot card, mounted without a DOM: the Variations button after the takes, More pictures and More
 * clips from this picture in the card's menu (off while the lead holds the project), the line for a running
 * variation, and the large viewer's footer acting on the take it shows.
 */
import { isValidElement, type ReactElement } from "react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
const hold = vi.hoisted(() => ({ value: null as string | null }));
vi.mock("../../lead/LeadHold", async (original) => ({ ...(await original<object>()), useLeadHold: () => hold.value }));
// The title field's unsaved-text store reads a context and the card's tab stops a layout effect, which the hook runner
// has no stand-ins for.
vi.mock("../../useCardTabStops", () => ({ useCardTabStops: () => undefined, setInnerTabStops: () => undefined }));
vi.mock("../../useUnsavedText", async (original) => ({
  ...(await original<object>()),
  useUnsavedText: () => ({ track: () => undefined, entry: null, notice: null }),
}));

import { ActionMenu } from "../../../../components/ActionMenu";
import { MediaViewer, type ViewerTakeActions } from "../../MediaViewer";
import { ShotCard, type ShotCardProps } from "../../ShotCard";
import { TakeCompare } from "../../TakeCompare";
import { TakesStrip } from "../../TakesStrip";
import { mountHook } from "../../__tests__/hookRunner";
import { VariationsButton } from "../VariationsButton";
import { fourTakes, shot } from "./fixtures";

type El = ReactElement<Record<string, unknown>>;
type Item = { id: string; label: string; onSelect: () => void; disabled?: boolean };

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

const noop = () => undefined;
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function card(extra: Partial<ShotCardProps> = {}) {
  const onVariations = vi.fn();
  const onDiscardTake = vi.fn();
  const onPickTake = vi.fn();
  const props: ShotCardProps = {
    projectId: "p", shot: fourTakes(), index: 0, count: 1, status: "done", staleAfter: null, kept: false, failure: null,
    tabbable: true, dragOver: false, disabled: false,
    onRename: noop, onPickTake, onToggleLock: noop, onToggleRedo: noop, onTransition: noop, onMove: noop,
    onEdit: noop, onKeep: noop, onRerun: noop, onRetry: noop, onRemove: noop, onDragStart: noop, onDragEnd: noop,
    onDropOn: noop, onDragOverCard: noop, onRedoClip: noop, onRedoStill: noop,
    onVariations, onDiscardTake,
    ...extra,
  };
  const mounted = mountHook(() => ShotCard(props) as El);
  const menu = () => (all(mounted.now, (el) => el.type === ActionMenu)[0].props.items as Item[]);
  return { onVariations, onDiscardTake, onPickTake, mounted, menu, item: (id: string) => menu().find((entry) => entry.id === id) };
}

describe("variations on the shot card", () => {
  it("puts the Variations button after the takes, opening the panel", () => {
    const view = card();
    const strip = all(view.mounted.now, (el) => el.type === TakesStrip)[0];
    const after = strip.props.after as El;
    expect(after.type).toBe(VariationsButton);
    (after.props.onOpen as () => void)();
    expect(view.onVariations).toHaveBeenCalledWith();
    expect(all(card({ onVariations: undefined }).mounted.now, (el) => el.type === TakesStrip)[0].props.after).toBeUndefined();
  });

  it("offers More pictures and More clips from this picture in the menu, from the take in use", () => {
    const view = card();
    expect(view.item("more-pictures")).toMatchObject({ label: "More pictures…", disabled: false });
    expect(view.item("more-clips")).toMatchObject({ label: "More clips from this picture…", disabled: false });
    view.item("more-pictures")!.onSelect();
    expect(view.onVariations).toHaveBeenLastCalledWith({ action: "more-stills" });
    view.item("more-clips")!.onSelect();
    expect(view.onVariations).toHaveBeenLastCalledWith({ action: "more-clips", takeId: "t1" });
  });

  it("offers plain More clips for a shot that starts from text, and nothing for an upload", () => {
    const text = card({ shot: fourTakes({ startFrom: "text" }) });
    expect(text.item("more-pictures")).toBeUndefined();
    expect(text.item("more-clips")?.label).toBe("More clips…");
    const upload = card({ shot: fourTakes({ startFrom: "upload" }) });
    expect(upload.item("more-pictures")).toBeUndefined();
    expect(upload.item("more-clips")).toBeUndefined();
    expect(card({ shot: shot([]) }).item("more-clips")).toBeUndefined();
  });

  it("keeps them off while the lead holds the project", () => {
    hold.value = "The lead is working on this project.";
    try {
      const view = card();
      expect(view.item("more-pictures")?.disabled).toBe(true);
      expect(view.item("more-clips")?.disabled).toBe(true);
    } finally {
      hold.value = null;
    }
  });

  it("says which variation is being made while a run makes them", () => {
    const line = (variation: ShotCardProps["variation"]) =>
      all(card({ variation }).mounted.now, (el) => typeof el.props.className === "string" && el.props.className.includes("shot-card__variation"))[0]?.props.children;
    expect(line({ kind: "clip", making: 2, total: 4, waiting: 2 })).toBe("Clip 2 of 4 is being made");
    expect(line(null)).toBeUndefined();
  });

  it("names the takes in its viewer and in Compare as the Variations panel does", async () => {
    const view = card();
    (all(view.mounted.now, (el) => el.type === TakesStrip)[0].props.onOpen as (id: string) => void)("t1");
    await flush();
    const items = all(view.mounted.now, (el) => el.type === MediaViewer)[0].props.items as { label: string }[];
    expect(items.map((item) => item.label)).toEqual(["Shot 1 · Picture 1, clip 1", "Shot 1 · Picture 2, clip 1", "Shot 1 · Picture 1, clip 2", "Shot 1 · Picture 3"]);
    const compare = (all(view.mounted.now, (el) => el.type === ActionMenu)[0].props.items as Item[]).find((item) => item.id === "compare")!;
    compare.onSelect();
    await flush();
    const nameOf = all(view.mounted.now, (el) => el.type === TakeCompare)[0].props.nameOf as (id: string) => string;
    expect(nameOf("t3")).toBe("Picture 1, clip 2");
  });

  it("gives the large viewer a footer that acts on the take it shows", async () => {
    const view = card();
    (all(view.mounted.now, (el) => el.type === TakesStrip)[0].props.onOpen as (id: string) => void)("t3");
    await flush();
    const actions = all(view.mounted.now, (el) => el.type === MediaViewer)[0].props.takeActions as ViewerTakeActions;
    expect(actions.activeTake).toBe("t1");
    expect(actions.fromPicture).toBe(true);
    actions.onUse!("t3");
    expect(view.onPickTake).toHaveBeenCalledWith("t3");
    actions.onDiscard!("t3");
    expect(view.onDiscardTake).toHaveBeenCalledWith("t3");
    actions.onMoreClips!("t2");
    expect(view.onVariations).toHaveBeenLastCalledWith({ action: "more-clips", takeId: "t2" });
  });
});
