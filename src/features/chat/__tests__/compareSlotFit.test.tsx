import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { emptyLaunchPreferences, emptyPreview } from "../../../defaults";
import type { ChatModelOption } from "../../../types/chat";

const { preview } = vi.hoisted(() => ({ preview: { current: null as unknown } }));
vi.mock("../CompareView", () => ({ useLaunchPreview: () => preview.current }));

import { CompareSlotFit } from "../CompareSlotFit";

const option = { key: "k", label: "Model", modelRef: "org/model", sizeGb: 8 } as ChatModelOption;
const render = (total: number) =>
  renderToStaticMarkup(<CompareSlotFit option={option} settings={emptyLaunchPreferences} totalMemoryGb={total} />);

describe("Compare slot fit chip (B1421)", () => {
  it("says whether the slot's model and cache fit this machine", () => {
    preview.current = { ...emptyPreview, optimizedCacheGb: 1, bits: 16, contextTokens: 8192 };
    expect(render(64)).toContain("Fits easily");
    expect(render(8)).not.toContain("Fits easily");
  });

  it("shows nothing before the cache is sized", () => {
    preview.current = emptyPreview;
    expect(render(64)).toBe("");
  });
});
