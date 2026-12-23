/** A button that goes away hands the keyboard to the heading above it, but only if it had the keyboard. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mountHook } from "../../features/storyboard/__tests__/hookRunner";
import { useFocusHandOn } from "../useFocusHandOn";

/** As much of the page as the hook reads: a card with a heading, a button under it and a field elsewhere. */
function page() {
  const doc = { body: {} as object, activeElement: null as object | null };
  const element = (over: object = {}) => ({
    tabIndex: 0, isConnected: true, hasAttribute: () => false, focus: vi.fn(() => { doc.activeElement = over; }), ...over,
  });
  const heading = element({ compareDocumentPosition: () => 4, getClientRects: () => [{}] });
  const card = { querySelectorAll: () => [heading], matches: () => false, parentElement: null };
  const button = element({ parentElement: card });
  const field = element();
  doc.activeElement = doc.body;
  vi.stubGlobal("document", doc);
  return { doc, heading, button, field };
}

const gone = async (button: object, before?: () => void) => {
  const ref = mountHook(() => useFocusHandOn()).now as unknown as (element: unknown) => void;
  ref(button);
  before?.();
  ref(null);
  await Promise.resolve();
};

describe("useFocusHandOn", () => {
  beforeEach(() => void vi.stubGlobal("Node", { DOCUMENT_POSITION_FOLLOWING: 4 }));
  afterEach(() => void vi.unstubAllGlobals());

  it("the heading above gets the keyboard the button had, without a scroll", async () => {
    const { doc, heading, button } = page();
    doc.activeElement = button;
    const ref = mountHook(() => useFocusHandOn()).now as unknown as (element: unknown) => void;
    ref(button);
    ref(null);
    doc.activeElement = doc.body; // the browser's own move, once the button is out of the page
    await Promise.resolve();
    expect(heading.focus).toHaveBeenCalledExactlyOnceWith({ preventScroll: true });
    expect(heading.tabIndex).toBe(-1);
  });

  it("a button that did not have it takes the keyboard from nobody", async () => {
    for (const where of ["field", "body"] as const) {
      const { doc, heading, button, field } = page();
      await gone(button, () => { doc.activeElement = where === "field" ? field : doc.body; });
      expect(heading.focus).not.toHaveBeenCalled();
      expect(heading.tabIndex).toBe(0);
    }
  });

  it("nothing moves when the keyboard is somewhere else by then", async () => {
    const { doc, heading, button, field } = page();
    doc.activeElement = button;
    const ref = mountHook(() => useFocusHandOn()).now as unknown as (element: unknown) => void;
    ref(button);
    ref(null);
    doc.activeElement = field;
    await Promise.resolve();
    expect(heading.focus).not.toHaveBeenCalled();
  });
});
