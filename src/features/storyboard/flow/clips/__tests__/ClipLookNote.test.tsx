/**
 * The picture check's label on the Clips step (D0234): shown only for a clip in use the check found wrong, with its
 * fault and "Remake clip"; nothing for a clip that passed or was not checked.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardClipLook, StoryboardShot } from "../../../../../types";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));

import { ClipLookNote } from "../ClipLookNote";

function shot(look: StoryboardClipLook | null | undefined, active = "t1"): StoryboardShot {
  return {
    id: "s1", title: "Ferry", activeTake: active,
    takes: [{ id: "t1", still: "a.png", clip: "a.mp4", hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "batch", basis: null, look }],
  } as unknown as StoryboardShot;
}

const BAD: StoryboardClipLook = { ok: false, score: 2, fault: "the coat turns blue in frames 4 to 8", model: "Qwen4", frames: 8 };

describe("ClipLookNote", () => {
  it("names the fault, says it can be wrong and offers a remake", () => {
    const html = renderToStaticMarkup(<ClipLookNote shot={shot(BAD)} disabled={false} onRemake={() => undefined} />);
    expect(html).toContain("the coat turns blue in frames 4 to 8");
    expect(html).toContain("It can be wrong");
    expect(html).toContain("Remake clip");
    expect(html).toContain('data-testid="clip-look-s1"');
    const blank = renderToStaticMarkup(<ClipLookNote shot={shot({ ...BAD, fault: " " })} disabled={false} onRemake={() => undefined} />);
    expect(blank).toContain("thinks this clip has a fault. It can be wrong");
  });

  it("shows nothing for a clip that passed, was not checked, or is not the one in use", () => {
    for (const s of [shot({ ...BAD, ok: true, fault: "" }), shot(null), shot(undefined), shot(BAD, "t2")]) {
      expect(renderToStaticMarkup(<ClipLookNote shot={s} disabled={false} onRemake={() => undefined} />)).toBe("");
    }
  });
});
