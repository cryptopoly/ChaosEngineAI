import { describe, expect, it } from "vitest";
import { mergeSavedSettings, providersPayload, revertSettings } from "../settingsPatch";
import type { SettingsDraft } from "../../../types/chat";

// SHELL-5 (D0291): Settings save each change at once; only the saved fields come back from the answer.

const BASE: SettingsDraft = {
  modelDirectories: [],
  preferredServerPort: 8876,
  allowRemoteConnections: false,
  requireApiAuth: true,
  remoteProviders: [],
  huggingFaceToken: "",
  hasHuggingFaceToken: false,
  huggingFaceTokenMasked: "",
  dataDirectory: "",
  imageOutputsDirectory: "",
  videoOutputsDirectory: "",
  locale: "system",
  clockFormat: "system",
};

const provider = (over: Partial<NonNullable<SettingsDraft["remoteProviders"]>[number]> = {}) => ({
  id: "p1", label: "One", apiBase: "https://a.test/v1", model: "m", apiKey: "", ...over,
});

describe("mergeSavedSettings", () => {
  it("takes only the fields that were sent", () => {
    const current = { ...BASE, imageOutputsDirectory: "/typed", locale: "de" };
    const saved = { ...BASE, imageOutputsDirectory: "/saved", locale: "fr", clockFormat: "24h" as const };
    const next = mergeSavedSettings(current, saved, { imageOutputsDirectory: "/saved" });
    expect(next.imageOutputsDirectory).toBe("/saved");
    expect(next.locale).toBe("de");
    expect(next.clockFormat).toBe("system");
  });

  it("clears a typed key once it was the one saved, keeps one typed since, and keeps typed labels", () => {
    const current = { ...BASE, remoteProviders: [provider({ apiKey: "sk-new", label: "Typed since" }), provider({ id: "p2", apiKey: "sk-later" })] };
    const saved = { ...BASE, remoteProviders: [provider({ hasApiKey: true, apiKeyMasked: "••••-new" }), provider({ id: "p2" })] };
    const sent = providersPayload({ ...current, remoteProviders: [provider({ apiKey: "sk-new" }), provider({ id: "p2", apiKey: "" })] });
    const next = mergeSavedSettings(current, saved, { remoteProviders: sent });
    expect(next.remoteProviders?.[0]).toMatchObject({ apiKey: "", hasApiKey: true, apiKeyMasked: "••••-new", label: "Typed since" });
    expect(next.remoteProviders?.[1].apiKey).toBe("sk-later");
  });

  it("shows a saved Hugging Face token as stored and empties the field", () => {
    const current = { ...BASE, huggingFaceToken: "hf_abc" };
    const saved = { ...BASE, hasHuggingFaceToken: true, huggingFaceTokenMasked: "••••_abc" };
    const next = mergeSavedSettings(current, saved, { huggingFaceToken: "hf_abc" });
    expect(next).toMatchObject({ huggingFaceToken: "", hasHuggingFaceToken: true, huggingFaceTokenMasked: "••••_abc" });
  });
});

describe("revertSettings", () => {
  it("puts a refused folder or list change back to its saved value", () => {
    const dirs = [{ id: "d", label: "D", path: "/d", enabled: true, source: "user" as const }];
    const current = { ...BASE, modelDirectories: dirs, videoOutputsDirectory: "/bad" };
    const next = revertSettings(current, BASE, { modelDirectories: dirs, videoOutputsDirectory: "/bad" });
    expect(next.modelDirectories).toEqual([]);
    expect(next.videoOutputsDirectory).toBe("");
  });

  it("a change of one model folder takes the whole list from the answer, or from what was saved before a refusal (MS-18)", () => {
    const dir = (id: string) => ({ id, label: id, path: `/${id}`, enabled: true, source: "user" as const });
    const change = { modelDirectoryChange: { action: "add" as const, label: "b", path: "/b" } };
    // "a" was added by another window meanwhile.
    expect(mergeSavedSettings(BASE, { ...BASE, modelDirectories: [dir("a"), dir("b")] }, change).modelDirectories.map((d) => d.id)).toEqual(["a", "b"]);
    expect(revertSettings({ ...BASE, modelDirectories: [dir("b")] }, { ...BASE, modelDirectories: [dir("a")] }, change).modelDirectories.map((d) => d.id)).toEqual(["a"]);
  });
});
