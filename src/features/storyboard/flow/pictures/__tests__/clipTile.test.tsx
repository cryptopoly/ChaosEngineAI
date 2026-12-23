/** A clip on the Clips step shows its small picture and is fetched only when it is to play. Mounted without a DOM. */
import { isValidElement, type ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, options: { defaultValue?: string } = {}) => options.defaultValue ?? "" }) }));
const media = vi.hoisted(() => ({ asked: [] as string[], near: true }));
vi.mock("../../../ProjectMedia", () => ({
  ProjectImage: () => null,
  useProjectFileUrl: (_project: string, rel: string | null, _version: string | null, options: { thumb?: number; target?: unknown } = {}) => {
    if (!rel) return null;
    if (options.target && !media.near) return null;
    media.asked.push(options.thumb ? `${rel} @${options.thumb}` : rel);
    return `blob:${rel}`;
  },
}));

import { mountHook } from "../../../__tests__/hookRunner";
import { project, shot, take } from "../../../variations/__tests__/fixtures";
import { ClipRow, type ClipRowProps } from "../../clips/ClipRow";
import { FlowTile } from "../parts";

type El = ReactElement<Record<string, unknown>>;

function find(node: unknown, match: (el: El) => boolean): El | null {
  if (Array.isArray(node)) return node.reduce<El | null>((found, child) => found ?? find(child, match), null);
  if (!isValidElement(node)) return null;
  const el = node as El;
  return match(el) ? el : find(el.props.children, match);
}

function mount(still: string | null = "media/a.png") {
  media.asked = [];
  const noop = () => undefined;
  const outer = mountHook(() => FlowTile({ projectId: "p", take: take("t1", 1, "a", "x"), kind: "clip", still, name: "Clip 1", picked: false, onPick: noop, onOpen: noop }) as El);
  const clip = () => find(outer.now, (el) => typeof el.type === "function" && "playing" in el.props)!;
  const inner = mountHook(() => (clip().type as (props: unknown) => El)(clip().props));
  const settle = async () => {
    await Promise.resolve();
    inner.rerender();
    await Promise.resolve();
  };
  return { root: () => outer.now.props as Record<"onMouseEnter" | "onMouseLeave" | "onFocus", () => void>, shown: () => inner.now, settle };
}

afterEach(() => vi.unstubAllGlobals());

describe("a clip on the Clips step", () => {
  it("shows the small picture, and fetches the clip the first time the pointer or the focus comes", async () => {
    for (const come of ["onMouseEnter", "onFocus"] as const) {
      const tile = mount();
      expect(tile.shown().type).toBe("img");
      expect(tile.shown().props.src).toBe("blob:media/a.png");
      expect(media.asked).toContain("media/a.png @256");
      expect(media.asked).not.toContain("media/x.mp4");
      tile.root()[come]();
      await tile.settle();
      expect(tile.shown().props).toMatchObject({ src: "blob:media/x.mp4#t=0.1", poster: "blob:media/a.png" });
      tile.root().onMouseLeave();
      await tile.settle();
      expect(tile.shown().type).toBe("video"); // fetched once, it stays
    }
  });

  it("shows the clip's own first frame when there is no picture it was made from, once it is near the screen", async () => {
    media.near = false;
    const tile = mount(null);
    expect(tile.shown().type).toBe("span");
    expect(media.asked).toEqual([]);
    media.near = true;
    await tile.settle();
    expect(tile.shown().type).toBe("video");
    expect(tile.shown().props.poster).toBeUndefined();
  });

  it("asks for the small picture only near the screen", async () => {
    media.near = false;
    const tile = mount();
    expect(tile.shown().type).toBe("span");
    expect(media.asked).toEqual([]);
    media.near = true;
    await tile.settle();
    expect(tile.shown().props.src).toBe("blob:media/a.png");
  });

  it("plays under the pointer, and stops at its first frame when that leaves", async () => {
    const tile = mount();
    tile.root().onMouseEnter();
    await tile.settle();
    const node = { play: vi.fn(() => Promise.resolve()), pause: vi.fn(), currentTime: 3 };
    (tile.shown() as unknown as { ref: { current: unknown } }).ref.current = node;
    tile.root().onMouseLeave();
    await tile.settle();
    expect(node.pause).toHaveBeenCalledTimes(1);
    expect(node.currentTime).toBe(0.1);
    tile.root().onMouseEnter();
    await tile.settle();
    expect(node.play).toHaveBeenCalledTimes(1);
    expect(node.pause).toHaveBeenCalledTimes(1);
  });

  it("the row gives each clip the picture it was made from, and none to a clip that is behind", () => {
    const behind = take("t2", 2, "b", "y", { settings: { clipStill: "another" } });
    const s = shot([take("t1", 1, "a", "x"), behind], { activeTake: "t1" });
    const quality = { target: { width: 1280, height: 720 }, takes: {} } as unknown as ClipRowProps["quality"];
    const row = mountHook(() => ClipRow({ project: project([s]), shot: s, number: 1, quality, slots: [], failure: null, count: 1, perClip: null, perFullClip: null, hold: null, makeOff: null, busy: false } as unknown as ClipRowProps) as El);
    const stills: unknown[] = [];
    find(row.now, (el) => { if (el.type === FlowTile) stills.push(el.props.still); return false; });
    expect(stills).toEqual(["media/a.png", null]);
  });
});
