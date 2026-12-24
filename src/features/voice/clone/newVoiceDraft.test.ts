import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const createClonedVoice = vi.hoisted(() => vi.fn());
vi.mock("./cloneApi", async (original) => ({ ...(await original<object>()), createClonedVoice }));

import { changeNewVoice, clearNewVoice, hasNewVoiceDraft, newVoiceDraft, saveNewVoice, setSample } from "./newVoiceDraft";

const details = { basis: "own" as const, speakerName: " Ada ", voiceName: "", confirmed: true };
const recorded = { blob: new Blob(["RIFF"]), seconds: 8 };

beforeEach(() => {
  vi.stubGlobal("window", { addEventListener: () => {}, removeEventListener: () => {} });
  createClonedVoice.mockReset();
});
afterEach(() => {
  clearNewVoice();
  vi.unstubAllGlobals();
});

describe("the New cloned voice form is kept until the voice is saved (SND-02)", () => {
  it("keeps one sample at a time", () => {
    expect(hasNewVoiceDraft()).toBe(false);
    setSample(null, recorded);
    expect(hasNewVoiceDraft()).toBe(true);
    expect(newVoiceDraft.get().recording).toMatchObject(recorded);
    const file = new File(["x"], "ada.mp3");
    setSample(file);
    expect(newVoiceDraft.get()).toMatchObject({ file, recording: null });
  });

  it("keeps everything when saving fails, and is empty once the voice is made", async () => {
    changeNewVoice({ details, sampleText: "hello" });
    setSample(null, recorded);
    createClonedVoice.mockRejectedValueOnce(new Error("disk full"));
    await saveNewVoice("m");
    expect(newVoiceDraft.get()).toMatchObject({ details, sampleText: "hello", recording: recorded, saving: false, error: { sentence: "disk full" } });
    createClonedVoice.mockResolvedValueOnce({ id: "v1", name: "Ada" });
    const saving = saveNewVoice("m");
    void saveNewVoice("m");
    await saving;
    expect(createClonedVoice).toHaveBeenCalledTimes(2);
    expect(createClonedVoice).toHaveBeenLastCalledWith({
      speakerName: "Ada", basis: "own", name: "Ada", sample: recorded.blob, sampleName: "recording.wav", referenceText: "hello", model: "m",
    });
    expect(newVoiceDraft.get()).toMatchObject({ saved: { id: "v1" }, recording: null, sampleText: "" });
  });
});
