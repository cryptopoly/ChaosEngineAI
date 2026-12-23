import { describe, expect, it } from "vitest";
import type { StoryboardTake, StoryboardTakeQuality } from "../../../types";
import { draftTag, takeQualityOf, takeSize, type TFn } from "../qualityText";

const t: TFn = (key, options) => {
  // Mirror the app's helper well enough for the sentences under test: ICU placeholders only.
  void key;
  return String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name] ?? ""));
};

function take(extra: Partial<StoryboardTake> = {}): StoryboardTake {
  return { id: "t1", still: "a.png", clip: null, hashes: {}, settings: {}, measuredSeconds: null, createdAt: 0, origin: "batch", basis: null, ...extra };
}

const draftQuality = (extra: Partial<StoryboardTakeQuality> = {}): StoryboardTakeQuality => ({
  pass: "draft", draft: true, still: { width: 640, height: 384 }, clip: null, stillStale: false, clipStale: false, ...extra,
});

describe("what a take was made at", () => {
  it("reads the half sizes the batch recorded", () => {
    const q = takeQualityOf(take({ clip: "c.mp4", renderPass: "draft", settings: { stillWidth: 640, stillHeight: 384, clipWidth: 640, clipHeight: 352, clipFps: 24 } }));
    expect(q.draft).toBe(true);
    expect(q.still).toEqual({ width: 640, height: 384 });
    expect(q.clip).toEqual({ width: 640, height: 352, fps: 24 });
    expect(takeSize(q)).toEqual({ width: 640, height: 352 });
  });

  it("uses the plain width and height only for the half made last (as the backend does)", () => {
    expect(takeQualityOf(take({ renderPass: "draft", settings: { width: 640, height: 384 } })).still).toEqual({ width: 640, height: 384 });
    // A take with a clip: the plain keys belong to the clip, not the still.
    const withClip = takeQualityOf(take({ clip: "c.mp4", settings: { width: 1280, height: 720, fps: 24 } }));
    expect(withClip.still).toBeNull();
    expect(withClip.clip).toEqual({ width: 1280, height: 720, fps: 24 });
  });

  it("is final without a pass, and has no size for an upload", () => {
    const q = takeQualityOf(take({ origin: "upload" }));
    expect(q.draft).toBe(false);
    expect(takeSize(q)).toBeNull();
  });

  it("prefers the guide's label", () => {
    const fromGuide = draftQuality();
    expect(takeQualityOf(take(), fromGuide)).toBe(fromGuide);
  });
});

describe("the draft tag", () => {
  it("names the size and explains it, with the film's size", () => {
    const tag = draftTag(t, draftQuality(), { width: 1280, height: 720 });
    expect(tag?.label).toBe("Draft 640 × 384");
    expect(tag?.title).toContain("made at 640 × 384");
    expect(tag?.title).toContain("The film is 1280 × 720");
    expect(tag?.title).toContain("choose this shot for final");
  });

  it("still explains a draft whose size was not recorded", () => {
    const tag = draftTag(t, draftQuality({ still: null }));
    expect(tag?.label).toBe("Draft");
    expect(tag?.title).toContain("smaller than the film");
    expect(draftTag(t, draftQuality(), null)?.title).toContain("made at 640 × 384, smaller than the film");
  });

  it("gives a final take no tag", () => {
    expect(draftTag(t, draftQuality({ pass: "final", draft: false }))).toBeNull();
    expect(draftTag(t, null)).toBeNull();
  });
});
