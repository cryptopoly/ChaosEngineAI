import { describe, expect, it } from "vitest";
import { DIALOG_FOCUSABLE, focusInDialogAbove, trapTabTarget } from "../useDialogFocus";

describe("trapTabTarget", () => {
  it("wraps Tab from the last control to the first and Shift+Tab the other way", () => {
    expect(trapTabTarget(3, 2, false)).toBe(0);
    expect(trapTabTarget(3, 0, true)).toBe(2);
  });

  it("lets the browser move focus inside the dialog", () => {
    expect(trapTabTarget(3, 1, false)).toBeNull();
    expect(trapTabTarget(3, 1, true)).toBeNull();
    expect(trapTabTarget(3, 0, false)).toBeNull();
  });

  it("pulls focus in when it is outside the dialog", () => {
    expect(trapTabTarget(3, -1, false)).toBe(0);
    expect(trapTabTarget(3, -1, true)).toBe(2);
  });

  it("does nothing for a dialog with no controls", () => {
    expect(trapTabTarget(0, -1, false)).toBeNull();
  });

  it("keeps a single control as the only stop", () => {
    expect(trapTabTarget(1, 0, false)).toBe(0);
    expect(trapTabTarget(1, 0, true)).toBe(0);
  });
});

// Stand-ins for DOM elements: what each contains, and the modal dialog it sits in.
interface Node { name: string; inside: Node[]; modal: Node | null; contains(other: Node): boolean; closest(selector: string): Node | null }
function node(name: string, parent: Node | null, isModal: boolean): Node {
  const made: Node = {
    name, inside: [], modal: null,
    contains(other) { return other === made || made.inside.some((child) => child.contains(other)); },
    closest() { return made.modal; },
  };
  made.modal = isModal ? made : (parent?.modal ?? null);
  parent?.inside.push(made);
  return made;
}

describe("focusInDialogAbove", () => {
  const page = node("page", null, false);
  const panel = node("panel", page, true);
  const panelButton = node("panel button", panel, false);
  const viewer = node("viewer", page, true);
  const viewerButton = node("viewer button", viewer, false);
  const popover = node("popover in the panel", panel, false);
  const loose = node("page button", page, false);
  const above = (dialog: Node, active: Node | null) => focusInDialogAbove(dialog as unknown as Element, active as unknown as Element | null);

  it("leaves Tab to a modal dialog opened over this one", () => {
    expect(above(panel, viewerButton)).toBe(true);
  });

  it("keeps Tab when focus is inside, lost, outside any dialog, or in the dialog around this one", () => {
    expect(above(panel, panelButton)).toBe(false);
    expect(above(viewer, viewerButton)).toBe(false);
    expect(above(panel, null)).toBe(false);
    expect(above(panel, loose)).toBe(false);
    expect(above(popover, panelButton)).toBe(false);
  });
});

describe("DIALOG_FOCUSABLE", () => {
  it("counts a player with controls as a Tab stop, so Tab passes it to the buttons under a clip", () => {
    const selectors = DIALOG_FOCUSABLE.split(",").map((part) => part.trim());
    expect(selectors).toContain("video[controls]");
    expect(selectors).toContain("audio[controls]");
  });
});
