import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { emptyPreview, emptyWorkspace } from "../../defaults";
import type { LaunchPreferences, UpdateSettingsPayload, WorkspaceData } from "../../types";
import { pass, renderHook, stubPage } from "./renderHook";

const updateSettings = vi.fn();
vi.mock("../../api", () => ({
  updateSettings: (patch: unknown) => updateSettings(patch),
  getCachePreview: () => Promise.resolve(emptyPreview),
}));

import { useSettings } from "../useSettings";

// What the backend keeps: no KV budget.
const { kvBudget: _kvBudget, ...SAVED } = { ...emptyWorkspace.settings.launchPreferences, fp16Layers: 0 };

describe("launch settings of a load from Select model", () => {
  let workspace: WorkspaceData;
  const setError = vi.fn();

  beforeEach(() => {
    vi.useFakeTimers();
    stubPage();
    (window as unknown as { setTimeout: unknown; clearTimeout: unknown }).setTimeout = setTimeout;
    (window as unknown as { setTimeout: unknown; clearTimeout: unknown }).clearTimeout = clearTimeout;
    workspace = { ...emptyWorkspace, settings: { ...emptyWorkspace.settings, launchPreferences: SAVED as LaunchPreferences } };
    setError.mockReset();
    updateSettings.mockReset().mockImplementation(async (patch: UpdateSettingsPayload) => ({ settings: { ...workspace.settings, ...patch } }));
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const open = async () => {
    const hook = await renderHook(() => useSettings(
      workspace,
      (next) => { workspace = typeof next === "function" ? next(workspace) : next; },
      vi.fn(), null, vi.fn(), setError, vi.fn(), "", vi.fn(async () => undefined), vi.fn(async () => undefined),
    ));
    await pass(0, () => hook.now.setLaunchSettings({ ...emptyWorkspace.settings.launchPreferences, ...SAVED }));
    return hook;
  };
  /** Changes settings in the dialog, then a load with them succeeds. */
  const loadWith = async (hook: Awaited<ReturnType<typeof open>>, change: () => void) => {
    await pass(0, change);
    const keep = hook.now.launchSettingsKeeper();
    await pass(0, () => void keep());
    await hook.again();
  };

  it("are saved as the defaults, and only when something changed", async () => {
    const hook = await open();
    await loadWith(hook, () => undefined);
    expect(updateSettings).not.toHaveBeenCalled();
    await loadWith(hook, () => {
      hook.now.updateLaunchSetting("maxTokens", 256);
      hook.now.updateLaunchSetting("contextTokens", 2048);
    });
    expect(updateSettings.mock.calls).toEqual([[{ launchPreferences: { ...SAVED, maxTokens: 256, contextTokens: 2048 } }]]);
    await loadWith(hook, () => undefined);
    expect(updateSettings).toHaveBeenCalledTimes(1);
    await hook.close();
  });

  it("do not take over the context a small model was held to, also not with the next model", async () => {
    const hook = await open();
    await loadWith(hook, () => hook.now.updateLaunchSetting("contextTokens", 8192, SAVED.contextTokens));
    await loadWith(hook, () => hook.now.updateLaunchSetting("contextTokens", 4096, 8192));
    expect(updateSettings).not.toHaveBeenCalled();
    await loadWith(hook, () => hook.now.updateLaunchSetting("contextTokens", 2048));
    expect(updateSettings.mock.calls[0][0].launchPreferences.contextTokens).toBe(2048);
    await hook.close();
  });

  it("say so when they could not be saved", async () => {
    const hook = await open();
    updateSettings.mockRejectedValue(new Error("disk full"));
    await loadWith(hook, () => hook.now.updateLaunchSetting("temperature", 0));
    expect(setError).toHaveBeenCalledWith("Failed to save settings.");
    await hook.close();
  });
});
