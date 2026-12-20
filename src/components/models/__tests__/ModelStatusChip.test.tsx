import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelStatusChip } from "../ModelStatusChip";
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
});
