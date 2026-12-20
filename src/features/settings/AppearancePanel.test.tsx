import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("../../api", () => ({ updateSettings: vi.fn(async () => ({})) }));

import { AppearancePanel } from "./AppearancePanel";

function render(): string {
  return renderToStaticMarkup(
    <AppearancePanel
      sidebarMode="collapsible"
      onSidebarModeChange={() => {}}
      sidebarKeepAllOpen={false}
      onSidebarKeepAllOpenChange={() => {}}
      showExperimentalTabs={false}
      uiScale={0.9}
      onUiScaleChange={() => {}}
    />,
  );
}

describe("AppearancePanel theme choice", () => {
  it("offers System, Dark and Light, with Dark chosen on an install that never chose", () => {
    const html = render();
    expect(html).toContain("Theme");
    for (const choice of ["system", "dark", "light"]) expect(html).toContain(`data-testid="theme-${choice}"`);
    expect(html).toMatch(/aria-checked="true"[^>]*data-testid="theme-dark"/);
    expect(html).toMatch(/aria-checked="false"[^>]*data-testid="theme-light"/);
    expect(html).toMatch(/aria-checked="false"[^>]*data-testid="theme-system"/);
  });
});
