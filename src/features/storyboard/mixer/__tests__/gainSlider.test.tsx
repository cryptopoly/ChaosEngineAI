/** The level slider of the selected clip or shot: what it sends, and when. Mounted without a DOM. */
import { isValidElement, type ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { mountHook } from "../../__tests__/hookRunner";
import { GainSlider } from "../ClipInspector";

type El = ReactElement<Record<string, unknown>>;

/** The props of the first element of this type. */
function find(node: unknown, type: string): unknown {
  if (Array.isArray(node)) return node.map((child) => find(child, type)).find(Boolean);
  if (!isValidElement(node)) return undefined;
  const el = node as El;
  return el.type === type ? el.props : find(el.props.children, type);
}

afterEach(() => vi.useRealTimers());

describe("a level changed while the film plays", () => {
  /** The slider over a project that saves what it is sent, or not. */
  function slider(saves: (db: number) => boolean = () => true) {
    const world = { value: -6, sent: [] as number[] };
    const onCommit = async (db: number) => {
      world.sent.push(db);
      return saves(db);
    };
    const view = mountHook(() => GainSlider({ label: "Gain", value: world.value, onCommit }) as El);
    const input = () => find(view.now, "input") as Record<"onPointerUp" | "onKeyUp" | "onBlur", () => void> & { value: number; disabled?: boolean; onChange: (event: unknown) => void };
    const to = (db: number) => input().onChange({ target: { valueAsNumber: db } });
    const saved = async (db: number) => {
      world.value = db;
      view.rerender();
      await Promise.resolve();
    };
    return { world, input, to, saved };
  }

  it("is sent once when it is let go, not again when the slider loses the focus", async () => {
    const { world, input, to } = slider();
    to(-10);
    to(-12);
    input().onPointerUp();
    input().onBlur();
    expect(world.sent).toEqual([-12]);
  });

  it("by keys is sent once they rest, with every press in it, and the slider stays on", async () => {
    vi.useFakeTimers();
    const { world, input, to, saved } = slider();
    for (const db of [-5.5, -5, -4.5]) {
      to(db);
      input().onKeyUp();
      vi.advanceTimersByTime(100);
    }
    expect(world.sent).toEqual([]);
    vi.advanceTimersByTime(400);
    expect(world.sent).toEqual([-4.5]);
    expect(input().disabled).toBeUndefined();
    // The answer comes after the next press: that press is kept, and sent.
    to(-4);
    input().onKeyUp();
    await saved(-4.5);
    expect(input().value).toBe(-4);
    vi.advanceTimersByTime(400);
    expect(world.sent).toEqual([-4.5, -4]);
    await saved(-4);
    await saved(-6); // Undo
    expect(input().value).toBe(-6);
  });

  it("that was not saved is sent again when the slider is left", async () => {
    const { world, input, to } = slider(() => false);
    to(-12);
    input().onPointerUp();
    await Promise.resolve();
    input().onBlur();
    expect(world.sent).toEqual([-12, -12]);
  });
});
