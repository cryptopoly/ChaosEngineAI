import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { emptyWorkspace } from "../../defaults";
import { pass, renderHook, stubPage } from "./renderHook";

vi.mock("../../api", () => ({
  checkBackend: () => Promise.resolve(true),
  getWorkspace: () => Promise.resolve(emptyWorkspace),
  getTauriBackendInfo: () => Promise.resolve(null),
}));
vi.mock("../../updater", () => ({ checkForUpdates: vi.fn() }));

import { useOwnError } from "../useOwnError";
import { useWorkspace } from "../useWorkspace";

// CHAT-15: an error went by itself after 8 s, before the person came back to the window.
describe("the error of the page", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    stubPage();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("stands until it is dismissed or the next action begins", async () => {
    const page = await renderHook(useWorkspace);
    await pass(100, () => page.now.setError("The model did not load."));
    await pass(20_000);
    expect(page.now.error).toBe("The model did not load.");
    await pass(0, () => page.now.setBusyAction(null)); // the end of an action
    expect(page.now.error).toBe("The model did not load.");
    await pass(0, () => page.now.setBusyAction("Loading model..."));
    expect(page.now.error).toBeNull();
    await page.close();
  });

  it("of data the app reads by itself goes when the data is there again, and no other goes with it", async () => {
    const page = await renderHook(() => {
      const workspace = useWorkspace();
      return { ...workspace, tellRead: useOwnError(workspace.setError) };
    });
    await pass(0, () => page.now.tellRead("The catalog could not be read."));
    expect(page.now.error).toBe("The catalog could not be read.");
    await pass(0, () => page.now.tellRead(null));
    expect(page.now.error).toBeNull();
    await pass(0, () => page.now.tellRead("The catalog could not be read."));
    await pass(0, () => page.now.setError("The reply stopped."));
    await pass(0, () => page.now.tellRead(null));
    expect(page.now.error).toBe("The reply stopped.");
    await pass(0, () => page.now.tellRead(null));
    expect(page.now.error).toBe("The reply stopped.");
    await page.close();
  });
});
