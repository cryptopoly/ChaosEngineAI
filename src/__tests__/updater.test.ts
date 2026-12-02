import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  check: vi.fn(),
  ask: vi.fn(),
  message: vi.fn(),
}));
vi.mock("@tauri-apps/plugin-updater", () => ({ check: mocks.check }));
vi.mock("@tauri-apps/plugin-process", () => ({ relaunch: vi.fn() }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ ask: mocks.ask, message: mocks.message }));

import { checkForUpdates } from "../updater";

describe("checkForUpdates dialogs", () => {
  beforeEach(() => {
    mocks.check.mockReset();
    mocks.ask.mockReset();
    mocks.message.mockReset();
  });

  it("tells the user they are up to date, through the translated strings", async () => {
    mocks.check.mockResolvedValue({ available: false });
    await checkForUpdates();
    expect(mocks.message).toHaveBeenCalledWith("You're on the latest version of ChaosEngineAI.", {
      title: "No updates",
      kind: "info",
    });
  });

  it("fills the version numbers into the prompt", async () => {
    mocks.check.mockResolvedValue({ available: true, version: "1.2.3", currentVersion: "1.2.0" });
    mocks.ask.mockResolvedValue(false);
    await checkForUpdates();
    expect(mocks.ask.mock.calls[0][0]).toContain("Version 1.2.3 is available (you're on 1.2.0).");
  });

  it("names the failure, and stays quiet for a silent check", async () => {
    mocks.check.mockRejectedValue(new Error("offline"));
    await checkForUpdates();
    expect(mocks.message.mock.calls[0][0]).toBe("Update check failed: Error: offline");
    mocks.message.mockReset();
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    await checkForUpdates({ silent: true });
    expect(mocks.message).not.toHaveBeenCalled();
  });
});
