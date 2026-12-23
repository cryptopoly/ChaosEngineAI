import { describe, expect, it } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../types";
import {
  DEFAULT_BRAND,
  brandOf,
  changedFields,
  inkOn,
  isHexColour,
  lengthLabel,
  lockedCount,
  planOf,
  reworkEdit,
  totalSeconds,
} from "../planLogic";

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: id, status: "idle", stillPrompt: "a cup", motionPrompt: "steam", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 3, revision: 1, id: "0123456789abcdef", name: "Tea", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [] }, shots: [], audio: [],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [], batches: [], undoStack: [], redoStack: [], ...extra,
  } as StoryboardProject;
}

describe("plan logic (S8)", () => {
  it("fills the plan and brand of a project saved before them", () => {
    expect(planOf(project())).toEqual({ brief: "", filmSeconds: null });
    expect(brandOf(project())).toEqual(DEFAULT_BRAND);
    const partial = brandOf(project({ brand: { ...DEFAULT_BRAND, captions: { font: "Avenir", colour: "#ffcc00", position: "top" } } }));
    expect(partial.captions.font).toBe("Avenir");
  });

  it("adds up the seconds and says them in minutes", () => {
    expect(totalSeconds([{ seconds: 4 }, { seconds: 6.25 }, { seconds: Number.NaN }])).toBe(10.3);
    expect(lengthLabel(90)).toEqual({ minutes: 1, seconds: 30 });
  });

  it("applies only what a rework changed", () => {
    const current = shot("a", { title: "Pot", stillPrompt: "a pot", motionPrompt: "steam", seconds: 4 });
    const suggestion = { title: "Pot", stillPrompt: "a pot, golden light", motionPrompt: "", seconds: 4 };
    expect(changedFields(current, suggestion)).toEqual(["stillPrompt"]);
    expect(reworkEdit(current, suggestion)).toEqual({ shotId: "a", stillPrompt: "a pot, golden light" });
    expect(reworkEdit(current, { ...suggestion, seconds: 6 })).toEqual({ shotId: "a", stillPrompt: "a pot, golden light", seconds: 6 });
  });

  it("counts the locked shots", () => {
    expect(lockedCount(project({ shots: [shot("a"), shot("b", { locked: true }), shot("c")] }))).toBe(1);
  });
});

describe("style logic (S15)", () => {
  it("picks readable ink and checks colours", () => {
    expect(inkOn("#ffffff")).toBe("#000000");
    expect(inkOn("#102030")).toBe("#ffffff");
    expect(isHexColour("#a1b2c3")).toBe(true);
    expect(isHexColour("#A1B2C3")).toBe(false);
    expect(isHexColour("red")).toBe(false);
  });
});
