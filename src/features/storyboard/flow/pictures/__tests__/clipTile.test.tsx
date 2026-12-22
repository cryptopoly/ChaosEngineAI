/** A clip on the Clips step shows its small picture and is fetched only when it is to play. Mounted without a DOM. */
import { isValidElement, type ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, options: { defaultValue?: string } = {}) => options.defaultValue ?? "" }) }));
const media = vi.hoisted(() => ({ asked: [] as string[] }));
vi.mock("../../../ProjectMedia", () => ({
  ProjectImage: () => null,
  useProjectFileUrl: (_project: string, rel: string | null, _version: string | null, options: { thumb?: number } = {}) => {
    if (!rel) return null;
    media.asked.push(options.thumb ? `${rel} @${options.thumb}` : rel);
    return `blob:${rel}`;
  },
}));

import { mountHook } from "../../../__tests__/hookRunner";
import { take } from "../../../variations/__tests__/fixtures";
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

  it("shows the clip's own first frame when there is no picture it was made from", () => {
    const tile = mount(null);
    expect(tile.shown().type).toBe("video");
    expect(tile.shown().props.poster).toBeUndefined();
  });
});
