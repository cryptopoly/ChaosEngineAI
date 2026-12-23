/** A clip's tile shows its small picture and fetches the clip only when it is to play (PF-9). Mounted without a DOM. */
import { isValidElement, type ReactElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, options: { defaultValue?: string } = {}) => options.defaultValue ?? "" }) }));
const media = vi.hoisted(() => ({ asked: [] as string[], waitsForScreen: [] as string[] }));
vi.mock("../../ProjectMedia", () => ({
  ProjectImage: () => null,
  useProjectFileUrl: (_project: string, rel: string | null, _version: string | null, options: { thumb?: number; target?: unknown } = {}) => {
    if (!rel) return null;
    if (options.target) media.waitsForScreen.push(rel);
    media.asked.push(options.thumb ? `${rel} @${options.thumb}` : rel);
    return `blob:${rel}`;
  },
}));

import { mountHook } from "../../__tests__/hookRunner";
import { VariationTile } from "../VariationTile";
import type { VariationTile as TileModel } from "../variationsLogic";
import { take } from "./fixtures";

type El = ReactElement<Record<string, unknown>>;

function find(node: unknown, match: (el: El) => boolean): El | null {
  if (Array.isArray(node)) return node.reduce<El | null>((found, child) => found ?? find(child, match), null);
  if (!isValidElement(node)) return null;
  const el = node as El;
  return match(el) ? el : find(el.props.children, match);
}

function mount(extra: Partial<TileModel> = {}) {
  media.asked = [];
  media.waitsForScreen = [];
  const noop = () => undefined;
  const tile: TileModel = { kind: "clip", take: take("t1", 1, "a", "x"), own: true, inFilm: false, isNew: false, behind: false, canUse: true, canDiscard: true, ...extra };
  const outer = mountHook(() => VariationTile({ projectId: "p", tile, name: "Clip 1", ticked: false, canTick: true, onOpen: noop, onUse: noop, onDiscard: noop, onTick: noop }) as El);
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

describe("a clip's tile", () => {
  it("shows the small picture, and fetches the clip the first time the pointer or the focus comes", async () => {
    for (const come of ["onMouseEnter", "onFocus"] as const) {
      const tile = mount();
      expect(tile.shown().type).toBe("img");
      expect(tile.shown().props.src).toBe("blob:media/a.png");
      expect(media.asked).not.toContain("media/x.mp4");
      tile.root()[come]();
      await tile.settle();
      expect(tile.shown().type).toBe("video");
      expect(tile.shown().props).toMatchObject({ src: "blob:media/x.mp4#t=0.1", poster: "blob:media/a.png" });
      tile.root().onMouseLeave();
      await tile.settle();
      expect(tile.shown().type).toBe("video"); // fetched once, it stays
    }
    expect(media.asked).toContain("media/a.png @256");
  });

  it("shows the clip's own first frame when it has no picture, or a picture made after it, fetched near the screen", () => {
    expect(mount({ take: take("t1", 1, null, "x") }).shown().type).toBe("video");
    expect(media.waitsForScreen).toContain("media/x.mp4");
    const behind = mount({ behind: true });
    expect(behind.shown().type).toBe("video");
    expect(media.waitsForScreen).toContain("media/x.mp4");
    expect(behind.shown().props.poster).toBeUndefined();
  });

  it("stays a picture when the system asks for reduced motion", async () => {
    vi.stubGlobal("window", { matchMedia: () => ({ matches: true }) });
    const tile = mount();
    tile.root().onMouseEnter();
    await tile.settle();
    expect(tile.shown().type).toBe("img");
    expect(media.asked).not.toContain("media/x.mp4");
  });
});
