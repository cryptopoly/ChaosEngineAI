import { beforeEach, describe, expect, it, vi } from "vitest";

const loadModel = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../api", async (original) => ({ ...(await original<object>()), loadModel }));

import { emptyLaunchPreferences } from "../../defaults";
import { performLoadModel, type LoadModelDeps } from "../loadModelAction";

const payload = { modelRef: "org/tide", modelName: "Tide 8B" };

function deps(refreshWorkspace: LoadModelDeps["refreshWorkspace"] = () => Promise.resolve()) {
  return {
    setError: vi.fn(), setBusyAction: vi.fn(), setLoadingModelName: vi.fn(), setWorkspace: vi.fn(),
    refreshWorkspace: vi.fn(refreshWorkspace), setActiveTab: vi.fn(), launchSettings: emptyLaunchPreferences,
    sanitizeSpeculativeForModel: () => ({ speculativeDecoding: false, treeBudget: 0 }), activeChatId: "s1",
  };
}

describe("performLoadModel", () => {
  beforeEach(() => {
    loadModel.mockReset();
  });

  it("is done once the model is loaded, without waiting for the whole workspace", async () => {
    loadModel.mockResolvedValue({ loadedModel: { ref: "org/tide" } });
    const never = deps(() => new Promise(() => undefined));
    await expect(performLoadModel(payload, never)).resolves.toMatchObject({ ok: true });
    expect(never.refreshWorkspace).toHaveBeenCalledWith("s1");
    expect(never.setBusyAction).toHaveBeenLastCalledWith(null);
  });

  it("does not call a loaded model failed when the workspace cannot be read after it", async () => {
    loadModel.mockResolvedValue({ loadedModel: { ref: "org/tide" } });
    const late = deps(() => Promise.reject(new Error("The request timed out.")));
    await expect(performLoadModel(payload, late)).resolves.toMatchObject({ ok: true });
    expect(late.setError.mock.calls).toEqual([[null]]);
  });

  it("a cancelled load is not an error, and the model is not loaded (SC-15)", async () => {
    loadModel.mockRejectedValue(new Error("Model load cancelled."));
    const cancelled = deps();
    await expect(performLoadModel(payload, cancelled)).resolves.toMatchObject({ ok: false });
    expect(cancelled.setError.mock.calls).toEqual([[null]]);
  });

  it("any other failure still says so", async () => {
    loadModel.mockRejectedValue(new Error("Not enough memory."));
    const failed = deps();
    await expect(performLoadModel(payload, failed)).resolves.toMatchObject({ ok: false });
    expect(failed.setError).toHaveBeenLastCalledWith("Failed to load Tide 8B: Not enough memory.");
  });

  it("says which model is loading, for as long as it is (SC-10)", async () => {
    loadModel.mockRejectedValue(new Error("Model load cancelled."));
    const named = deps();
    await performLoadModel(payload, named);
    expect(named.setLoadingModelName.mock.calls).toEqual([["Tide 8B"], [null]]);
  });
});
