import { beforeEach, describe, expect, it, vi } from "vitest";

const { loadModel, getWorkspace } = vi.hoisted(() => ({ loadModel: vi.fn(), getWorkspace: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../api", async (original) => ({ ...(await original<object>()), loadModel, getWorkspace }));

import { emptyLaunchPreferences, emptyWorkspace } from "../../defaults";
import type { WorkspaceData } from "../../types";
import { performLoadModel } from "../loadModelAction";

const payload = { modelRef: "org/tide", modelName: "Tide 8B" };

function deps() {
  return {
    setError: vi.fn(), setBusyAction: vi.fn(), setLoadingModelName: vi.fn(), setWorkspace: vi.fn(), setActiveTab: vi.fn(),
    launchSettings: emptyLaunchPreferences, sanitizeSpeculativeForModel: () => ({ speculativeDecoding: false, treeBudget: 0 }),
  };
}

describe("performLoadModel", () => {
  beforeEach(() => {
    loadModel.mockReset();
    getWorkspace.mockReset().mockResolvedValue(emptyWorkspace);
  });

  it("is done once the model is loaded, without waiting for the whole workspace", async () => {
    loadModel.mockResolvedValue({ loadedModel: { ref: "org/tide" } });
    getWorkspace.mockReturnValue(new Promise(() => undefined));
    const never = deps();
    await expect(performLoadModel(payload, never)).resolves.toMatchObject({ ok: true });
    expect(getWorkspace).toHaveBeenCalledTimes(1);
    expect(never.setBusyAction).toHaveBeenLastCalledWith(null);
  });

  it("does not call a loaded model failed when the workspace cannot be read after it", async () => {
    loadModel.mockResolvedValue({ loadedModel: { ref: "org/tide" } });
    getWorkspace.mockRejectedValue(new Error("The request timed out."));
    const late = deps();
    await expect(performLoadModel(payload, late)).resolves.toMatchObject({ ok: true });
    expect(late.setError.mock.calls).toEqual([[null]]);
  });

  it("a workspace read before a reply ended does not bring the chat of then back", async () => {
    loadModel.mockResolvedValue({ loadedModel: { ref: "org/tide" } });
    const chat = (text: string) => [{ id: "s1", messages: [{ role: "assistant", text }] }] as unknown as WorkspaceData["chatSessions"];
    let shown: WorkspaceData = { ...emptyWorkspace, chatSessions: chat("The old reply.") };
    let answer: (read: WorkspaceData) => void = () => undefined;
    getWorkspace.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    const slow = deps();
    slow.setWorkspace.mockImplementation((next: WorkspaceData | ((now: WorkspaceData) => WorkspaceData)) => {
      shown = typeof next === "function" ? next(shown) : next;
    });
    await performLoadModel(payload, slow);
    shown = { ...shown, chatSessions: chat("The new reply.") };
    answer({ ...emptyWorkspace, libraryStatus: "ready", chatSessions: chat("The old reply.") });
    await vi.waitFor(() => expect(shown.libraryStatus).toBe("ready"));
    expect(shown.chatSessions[0].messages[0].text).toBe("The new reply.");
  });

  it.each(["Model load cancelled.", "A newer load request replaced this one."])("%s: not an error, and the model is not loaded (SC-15)", async (detail) => {
    loadModel.mockRejectedValue(new Error(detail));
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
    let shown: string | null = null;
    named.setLoadingModelName.mockImplementation((next: string | null | ((now: string | null) => string | null)) => {
      shown = typeof next === "function" ? next(shown) : next;
    });
    const load = performLoadModel(payload, named);
    expect(shown).toBe("Tide 8B");
    await load;
    expect(shown).toBeNull();
  });

  it("the end of a load leaves the name of the model picked meanwhile", async () => {
    let refuse = (_: Error) => {};
    loadModel.mockReturnValueOnce(new Promise((_, reject) => { refuse = reject; })).mockReturnValueOnce(new Promise(() => undefined));
    const named = deps();
    let shown: string | null = null;
    named.setLoadingModelName.mockImplementation((next: string | null | ((now: string | null) => string | null)) => {
      shown = typeof next === "function" ? next(shown) : next;
    });
    const first = performLoadModel(payload, named);
    void performLoadModel({ ...payload, modelRef: "other", modelName: "Reef 4B" }, named);
    refuse(new Error("A newer load request replaced this one."));
    await first;
    expect(shown).toBe("Reef 4B");
  });
});
