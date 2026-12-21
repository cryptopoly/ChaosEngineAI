import { describe, expect, it, vi } from "vitest";
import { onSettingsSectionRequest, requestSettingsSection, requestedSettingsSection } from "../settingsSection";

describe("opening Settings at a section (SHELL-21)", () => {
  it("keeps a request made before Settings mounts until Settings listens", () => {
    requestSettingsSection("diagnostics");
    expect(requestedSettingsSection()).toBe("diagnostics");
    const stop = onSettingsSectionRequest(() => undefined);
    expect(requestedSettingsSection()).toBeNull();
    stop();
  });

  it("switches an open Settings at once", () => {
    const listener = vi.fn();
    const stop = onSettingsSectionRequest(listener);
    requestSettingsSection("diagnostics");
    stop();
    expect(listener).toHaveBeenCalledWith("diagnostics");
    expect(requestedSettingsSection()).toBeNull();
  });
});
