import { describe, expect, it } from "vitest";
import { VIDEO_ASPECTS } from "../../../utils/sizePresets";
import { videoEngineProblem } from "../videoStudioStatus";
import { clampNumFrames, defaultNumFramesFor } from "../../../hooks/videoStateDefaults";
import {
  framesForSeconds, isOtherShape, lengthChoices, offeredAspects, offeredLengths, offeredResolutions, sizeForPicture, snapSide, type SizeRisk,
} from "../videoStudioFit";

const WIDE = VIDEO_ASPECTS[0];
const NO_LIMIT = { maxSide: 8192 };
const upTo = (pixels: number) => (size: { width: number; height: number }): SizeRisk =>
  size.width * size.height > pixels ? "danger" : "safe";

describe("offered resolution tiles", () => {
  it("offers every size when all of them fit", () => {
    const offered = offeredResolutions({ aspect: WIDE, limit: NO_LIMIT, riskFor: () => "safe" });
    expect(offered.tiles.map((tile) => tile.item.id)).toEqual(["sd", "hd", "fhd", "qhd", "uhd", "8k"]);
    expect(offered.hidden).toBeNull();
  });

  it("leaves out sizes at danger level and names memory as the reason", () => {
    const offered = offeredResolutions({ aspect: WIDE, limit: NO_LIMIT, riskFor: upTo(1280 * 720) });
    expect(offered.tiles.map((tile) => tile.item.id)).toEqual(["sd", "hd"]);
    expect(offered.hidden).toBe("memory");
  });

  it("keeps a caution size: only a refusal is hidden", () => {
    const offered = offeredResolutions({ aspect: WIDE, limit: NO_LIMIT, riskFor: () => "caution" });
    expect(offered.tiles).toHaveLength(6);
  });

  it("keeps the smallest size when none fits, and the size in use", () => {
    const none = offeredResolutions({ aspect: WIDE, limit: NO_LIMIT, riskFor: () => "danger" });
    expect(none.tiles.map((tile) => tile.item.id)).toEqual(["sd"]);
    const inUse = offeredResolutions({ aspect: WIDE, limit: NO_LIMIT, riskFor: () => "danger", activeId: "fhd" });
    expect(inUse.tiles.map((tile) => tile.item.id)).toEqual(["sd", "fhd"]);
    expect(inUse.hidden).toBe("memory");
  });

  it("names the model when only its own limit cuts the list", () => {
    const offered = offeredResolutions({ aspect: WIDE, limit: { maxSide: 1280 }, riskFor: () => "safe" });
    expect(offered.tiles.map((tile) => tile.item.id)).toEqual(["sd", "hd"]);
    expect(offered.hidden).toBe("model");
  });
});

describe("offered shapes and lengths", () => {
  it("offers the shapes inside the model's limit, plus the one in use", () => {
    const limit = { maxSide: 1280 };
    const ids = offeredAspects({ shortEdge: 720, limit }).map((tile) => tile.item.id);
    expect(ids).toContain("16:9");
    expect(ids).not.toContain("21:9");
    expect(offeredAspects({ shortEdge: 720, limit, activeId: "21:9" }).map((tile) => tile.item.id)).toContain("21:9");
  });

  it("turns seconds into 8k + 1 frames", () => {
    expect(framesForSeconds(4, 24)).toBe(97);
    expect(framesForSeconds(2, 16)).toBe(33);
    expect(framesForSeconds(0.1, 24)).toBe(9);
  });

  it("lists the common lengths with the model's own default", () => {
    expect(lengthChoices(5)).toEqual([2, 4, 5, 6, 8]);
    expect(lengthChoices(null)).toEqual([2, 4, 6, 8]);
  });

  it("leaves out lengths that cannot run, keeps the shortest when none can, and caps at the Frames field's limit", () => {
    const some = offeredLengths({ fps: 24, choices: [2, 4, 6, 8], riskFor: (frames) => (frames > 100 ? "danger" : "safe") });
    expect(some.tiles.map((tile) => tile.seconds)).toEqual([2, 4]);
    expect(some.hidden).toBe(true);
    const none = offeredLengths({ fps: 24, choices: [2, 4], riskFor: () => "danger" });
    expect(none.tiles.map((tile) => tile.seconds)).toEqual([2]);
    const capped = offeredLengths({ fps: 60, choices: [2, 4, 6], riskFor: () => "safe" });
    expect(capped.tiles.map((tile) => tile.seconds)).toEqual([2, 4]);
    expect(capped.hidden).toBe(false);
    expect(offeredLengths({ fps: 0, choices: [2], riskFor: () => "safe" }).tiles).toEqual([]);
  });
});

describe("why sizes are left out", () => {
  it("names the app's size cap when the model has no limit of its own", () => {
    const offered = offeredResolutions({ aspect: WIDE, limit: {}, riskFor: () => "safe" });
    expect(offered.tiles.map((tile) => tile.item.id)).toEqual(["sd", "hd", "fhd", "qhd", "uhd"]);
    expect(offered.hidden).toBe("cap");
  });

  it("names the model when its pixel limit cuts the list, and memory before either", () => {
    expect(offeredResolutions({ aspect: WIDE, limit: { maxPixels: 1280 * 720 }, riskFor: () => "safe" }).hidden).toBe("model");
    expect(offeredResolutions({ aspect: WIDE, limit: {}, riskFor: upTo(1280 * 720) }).hidden).toBe("memory");
    expect(offeredResolutions({ aspect: WIDE, limit: { maxSide: 1280 }, riskFor: upTo(900 * 520) }).hidden).toBe("memory");
  });
});

describe("what stops an installed model", () => {
  const fine = { ltx2Missing: false, restartRequired: false, engineAvailable: true, engineUnknown: false, mlxVideoMissing: false, gpuInactive: false };

  it("is nothing when the engine is there", () => {
    expect(videoEngineProblem(fine)).toBeNull();
  });

  it("names each missing engine, a pending restart and a GPU that is not in use", () => {
    expect(videoEngineProblem({ ...fine, ltx2Missing: true })).toBe("ltx2");
    expect(videoEngineProblem({ ...fine, restartRequired: true, engineAvailable: false })).toBe("restart");
    expect(videoEngineProblem({ ...fine, engineAvailable: false })).toBe("runtime");
    expect(videoEngineProblem({ ...fine, engineAvailable: false, engineUnknown: true })).toBe("unknown");
    expect(videoEngineProblem({ ...fine, mlxVideoMissing: true })).toBe("mlxVideo");
    expect(videoEngineProblem({ ...fine, gpuInactive: true })).toBe("gpuInactive");
  });
});

describe("numbers typed into the fields (VID-17)", () => {
  it("rounds a side to the model's own step, inside its limits", () => {
    expect([777, 501].map((side) => snapSide(side, { maxSide: 4096 }, 64, 832))).toEqual([768, 512]);
    expect(snapSide(777, { maxSide: 4096 }, 16, 832)).toBe(784);
    expect(snapSide(20000, { maxSide: 1280 }, 64, 832)).toBe(1280);
    expect(snapSide(20000, { maxSide: 1000 }, 64, 832)).toBe(960);
    expect(snapSide(10, { maxSide: 1280 }, 64, 832)).toBe(256);
    expect(snapSide(Number.NaN, { maxSide: 1280 }, 64, 832)).toBe(832);
  });

  it("rounds a frame count to one the model takes", () => {
    const ltx = { frameStep: 8, frameOffset: 1 };
    const h3 = { frameStep: 17, frameOffset: 5 };
    expect([100, 50, 1, 9999].map((frames) => clampNumFrames(frames, ltx))).toEqual([97, 49, 9, 257]);
    expect([100, 1, 9999].map((frames) => clampNumFrames(frames, h3))).toEqual([107, 5, 243]);
    expect([50, 1, 9999].map((frames) => clampNumFrames(frames))).toEqual([49, 5, 257]);
    expect(defaultNumFramesFor(4, 24, h3)).toBe(90);
    expect(offeredLengths({ fps: 24, choices: [2, 4], grid: h3, riskFor: () => "safe" }).tiles.map((tile) => tile.frames)).toEqual([56, 90]);
  });
});

describe("the size for a start picture of another shape (VID-11)", () => {
  const landscape = { width: 768, height: 512 };

  it("offers the picture's shape at the same short edge", () => {
    expect(sizeForPicture({ width: 768, height: 1344 }, landscape, 480, NO_LIMIT)).toEqual({ width: 512, height: 896 });
    expect(sizeForPicture({ width: 1024, height: 1024 }, landscape, 480, NO_LIMIT)).toEqual({ width: 512, height: 512 });
  });

  it("speaks of a shape only when it is clearly another: a tenth off, not a twentieth", () => {
    const off = (share: number) => isOtherShape({ width: 1500 * (1 + share), height: 1000 }, landscape);
    expect([0, 0.05, -0.05, 0.15, -0.15].map(off)).toEqual([false, false, false, true, true]);
    expect(isOtherShape({ width: 6000, height: 300 }, landscape)).toBe(true);
    expect(isOtherShape({ width: 768, height: 1344 }, { width: Number.NaN, height: 512 })).toBe(false); // a side is being typed
    expect(isOtherShape({ width: 768, height: 512 }, { width: 76, height: 512 })).toBe(false);
  });

  it("offers no size where the model makes none that comes closer", () => {
    expect(sizeForPicture({ width: 6000, height: 300 }, landscape, 480, { maxSide: 1280 })).toBeNull();
    expect(sizeForPicture({ width: 200, height: 4000 }, landscape, 480, { maxSide: 1280 })).toBeNull();
  });

  it("takes a smaller size where the model's limit asks for one", () => {
    expect(sizeForPicture({ width: 900, height: 1600 }, { width: 1280, height: 704 }, 720, { maxSide: 1000 })).toEqual({ width: 512, height: 896 });
  });
});
