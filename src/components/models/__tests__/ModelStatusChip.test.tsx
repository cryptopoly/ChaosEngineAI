import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { ModelStatusChip } from "../ModelStatusChip";
import type { ResolvedModelStatus } from "../modelStatus";

const installed: ResolvedModelStatus = { state: "installed", bucket: "installed", chip: "installed", loaded: false, download: null };

describe("ModelStatusChip (B0457)", () => {
  it("shows the status word beside the icon, not only in its tooltip", () => {
    const html = renderToStaticMarkup(<ModelStatusChip status={installed} />);
    expect(html).toContain('class="model-status-chip__word"');
    expect(html).toMatch(/model-status-chip__word[^>]*>Installed</);
  });
});
