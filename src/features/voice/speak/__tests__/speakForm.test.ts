import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { changeSpeakForm, readSpeakForm, replaceSpeakText, speakForm } from "../speakForm";

let kept: Record<string, string>;

beforeEach(() => {
  kept = {};
  vi.stubGlobal("window", {
    sessionStorage: { getItem: (key: string) => kept[key] ?? null, setItem: (key: string, value: string) => void (kept[key] = value) },
  });
  changeSpeakForm({ text: "", replaced: "" });
});
afterEach(() => vi.unstubAllGlobals());

describe("what is typed on Speak (SND-02)", () => {
  it("is there again after the page is loaded again", () => {
    changeSpeakForm({ text: "A long story", styles: { design: "calm" }, pitch: 2 });
    expect(speakForm.get()).toMatchObject({ text: "A long story", pitch: 2 });
    expect(readSpeakForm()).toMatchObject({ text: "A long story", styles: { design: "calm" }, pitch: 2, speed: null });
  });

  it("starts empty with nothing kept, or with something that cannot be read", () => {
    kept = {};
    expect(readSpeakForm().text).toBe("");
    kept = { "chaosengine.speakForm.v1": "{oops" };
    expect(readSpeakForm().text).toBe("");
    kept = { "chaosengine.speakForm.v1": "[1]" };
    expect(readSpeakForm().styles).toEqual({});
  });

  it("can be brought back when Speak again takes its place", () => {
    replaceSpeakText("from the Library");
    expect(speakForm.get()).toMatchObject({ text: "from the Library", replaced: "" });
    changeSpeakForm({ text: "typed" });
    replaceSpeakText("from the Library");
    expect(speakForm.get()).toMatchObject({ text: "from the Library", replaced: "typed" });
    replaceSpeakText("from the Library");
    expect(speakForm.get().replaced).toBe("typed");
  });
});
