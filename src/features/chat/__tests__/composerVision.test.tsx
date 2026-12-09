import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../voice/ComposerMicButton", () => ({ ComposerMicButton: () => null }));

import { emptyLaunchPreferences } from "../../../defaults";
import { LaunchMemorySwitches } from "../../../components/LaunchMemorySwitches";
import { ComposerVisionOffNotice, visionBlocksSend } from "../ChatComposer";

describe("a GGUF loaded with Vision off", () => {
  it("holds an attached image instead of sending or dropping it", () => {
    expect(visionBlocksSend(true, 1)).toBe(true);
    expect(visionBlocksSend(true, 0)).toBe(false);
    expect(visionBlocksSend(false, 2)).toBe(false);
  });

  it("says so and offers the reload with Vision on", () => {
    const html = renderToStaticMarkup(<ComposerVisionOffNotice onReload={() => undefined} />);
    expect(html).toContain("loaded with Vision off");
    expect(html).toContain("Reload with Vision on");
  });
});

describe("the Vision launch switch", () => {
  const render = (isGgufBackend: boolean, visionProjector: boolean) => renderToStaticMarkup(
    <LaunchMemorySwitches settings={emptyLaunchPreferences} onChange={() => undefined} isGgufBackend={isGgufBackend}
      visionProjector={visionProjector} expandedInfo={null} onExpandedInfoChange={() => undefined} />,
  );

  it("is offered only for a GGUF with a vision projector beside it, and starts off", () => {
    const html = render(true, true);
    expect(html).toContain("Vision (image input)");
    expect(html).not.toMatch(/checked=""[^>]*>\s*<span>Vision/);
    expect(emptyLaunchPreferences.vision).toBe(false);
    expect(render(true, false)).not.toContain("Vision (image input)");
    expect(render(false, true)).not.toContain("Vision (image input)");
  });
});
