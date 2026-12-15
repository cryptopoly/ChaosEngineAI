/** Where focus goes when the count-and-time popover closes with focus inside it. */
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { popoverFocusBack } from "../MorePopover";

// Stand-ins for elements: whether each is still in the page, and what a panel holds.
function el(name: string, isConnected = true, holds: object[] = [], first: object | null = null) {
  return { name, isConnected, contains: (other: object) => holds.includes(other), querySelector: () => first } as unknown as HTMLElement;
}

describe("popoverFocusBack", () => {
  const close = el("Close");
  const moreClips = el("More clips from Picture 2");
  const panel = el("panel", true, [close, moreClips], close);

  it("goes back to the button in the panel that opened it", () => {
    expect(popoverFocusBack(moreClips, panel)).toBe(moreClips);
  });

  it("stays in the panel when the opener is behind it (a card's menu) or gone (a picture shown large that closed)", () => {
    expect(popoverFocusBack(el("More actions for shot 1"), panel)).toBe(close);
    expect(popoverFocusBack(el("More clips from this picture", false), panel)).toBe(close);
    expect(popoverFocusBack(null, panel)).toBe(close);
  });

  it("goes back to the opener when the popover sits in no panel, and nowhere when both are gone", () => {
    const opener = el("More pictures…");
    expect(popoverFocusBack(opener, null)).toBe(opener);
    expect(popoverFocusBack(el("gone", false), el("panel", false))).toBeNull();
  });
});
