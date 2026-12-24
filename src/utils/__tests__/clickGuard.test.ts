/** The second click of a double click on Download must not start or pause anything (MS-05). */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { guardClicks } from "../clickGuard";

type Listener = (event: object) => void;
let listeners: Set<Listener>;

/** A click on the page: true when it reaches the button under it. */
function click(timeStamp: number, clientX = 100, clientY = 100): boolean {
  const event = { timeStamp, clientX, clientY, preventDefault: vi.fn(), stopImmediatePropagation: vi.fn() };
  for (const listener of [...listeners]) listener(event);
  return event.stopImmediatePropagation.mock.calls.length === 0;
}

describe("guardClicks", () => {
  beforeEach(() => {
    listeners = new Set();
    vi.stubGlobal("window", {
      addEventListener: (_type: string, listener: Listener) => listeners.add(listener),
      removeEventListener: (_type: string, listener: Listener) => listeners.delete(listener),
    });
  });
  afterEach(() => void vi.unstubAllGlobals());

  it("a click right after one on Download, at the same place, does nothing", () => {
    guardClicks({ timeStamp: 1000, clientX: 100, clientY: 100 });
    expect(click(1250, 103, 98)).toBe(false);
    // Someone who goes on clicking is still in the same double click.
    expect(click(1600)).toBe(false);
    expect(click(2200)).toBe(true);
    expect(listeners.size).toBe(0);
  });

  it("a click somewhere else works at once and ends it", () => {
    guardClicks({ timeStamp: 1000, clientX: 100, clientY: 100 });
    expect(click(1100, 100, 160)).toBe(true);
    expect(click(1200)).toBe(true);
    expect(listeners.size).toBe(0);
  });

  it("after a question nothing on the page is hit by its second click", () => {
    vi.stubGlobal("performance", { now: () => 1000 });
    guardClicks();
    expect(click(1200, 700, 20)).toBe(false);
    expect(click(1800, 700, 20)).toBe(true);
  });
});
