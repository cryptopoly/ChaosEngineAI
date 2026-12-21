import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelStatusChip, ModelStatusPill } from "../ModelStatusChip";
import { resolveModelStatus } from "../modelStatus";

describe("ModelStatusChip (B0476)", () => {
  it("prints the status word beside its icon", () => {
    const installed = resolveModelStatus({ availableLocally: true, hasLocalData: true, loaded: false });
    const html = renderToStaticMarkup(<ModelStatusChip status={installed} />);
    expect(html).toContain("status-icon-pill--labelled");
    expect(html).toContain('<span class="status-icon-pill__label" aria-hidden="true">Installed</span>');
    const missing = resolveModelStatus({ availableLocally: false, hasLocalData: false });
    expect(renderToStaticMarkup(<ModelStatusChip status={missing} />)).toContain(">Not installed</span>");
  });

  it("draws Not installed as plain muted words, never a warning pill (CHAT-7, MEDIA-5)", () => {
    const missing = resolveModelStatus({ availableLocally: false, hasLocalData: false });
    const html = renderToStaticMarkup(<ModelStatusChip status={missing} />);
    expect(html).toBe('<span class="model-status-quiet">Not installed</span>');
    expect(html).not.toContain("status-icon-pill");
  });

  it("keeps the coloured pill for a state worth a look, in one shape (MEDIA-6)", () => {
    const partial = resolveModelStatus({ availableLocally: false, hasLocalData: true });
    expect(renderToStaticMarkup(<ModelStatusChip status={partial} />)).toContain("status-icon-pill--incomplete status-icon-pill--labelled");
    const licence = renderToStaticMarkup(<ModelStatusPill kind="incomplete" label="Needs licence" />);
    expect(licence).toContain("status-icon-pill--incomplete status-icon-pill--labelled");
    expect(licence).toContain(">Needs licence</span>");
  });
});
