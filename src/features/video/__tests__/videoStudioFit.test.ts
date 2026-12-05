import { describe, expect, it } from "vitest";
import { VIDEO_ASPECTS } from "../../../utils/sizePresets";
import { framesForSeconds, lengthChoices, offeredAspects, offeredLengths, offeredResolutions, type SizeRisk } from "../videoStudioFit";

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
