import { describe, expect, it, vi } from "vitest";
import { onSettingsSectionRequest, requestSettingsSection, takeRequestedSettingsSection } from "../settingsSection";

describe("opening Settings at a section (SHELL-21)", () => {
  it("keeps a request made before Settings mounts, once", () => {
    requestSettingsSection("diagnostics");
    expect(takeRequestedSettingsSection()).toBe("diagnostics");
    expect(takeRequestedSettingsSection()).toBeNull();
  });

  it("switches an open Settings at once", () => {
    const listener = vi.fn();
    const stop = onSettingsSectionRequest(listener);
    requestSettingsSection("diagnostics");
    stop();
    expect(listener).toHaveBeenCalledWith("diagnostics");
    expect(takeRequestedSettingsSection()).toBeNull();
  });
});
