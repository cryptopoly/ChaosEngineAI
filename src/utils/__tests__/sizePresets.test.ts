import { describe, expect, it } from "vitest";
import {
  IMAGE_ASPECTS,
  VIDEO_ASPECTS,
  fitsLimit,
  nearestAspect,
  nearestMegapixels,
  nearestVideoResolution,
  sizeForPixels,
  sizeForShortEdge,
} from "../sizePresets";

const aspect = (id: string) => [...IMAGE_ASPECTS, ...VIDEO_ASPECTS].find((a) => a.id === id)!;

describe("sizePresets", () => {
  it("gives multiples of 64 near the asked pixel count", () => {
    const one = sizeForPixels(aspect("1:1"), 1_000_000);
    expect(one).toEqual({ width: 1024, height: 1024 });
    const wide = sizeForPixels(aspect("16:9"), 2_000_000);
    expect(wide.width % 64).toBe(0);
    expect(wide.height % 64).toBe(0);
    expect(Math.abs(wide.width * wide.height - 2_000_000)).toBeLessThan(250_000);
    expect(wide.width).toBeGreaterThan(wide.height);
  });

  it("names video resolutions by the short edge, both orientations", () => {
    expect(sizeForShortEdge(aspect("16:9"), 1080)).toEqual({ width: 1920, height: 1088 });
    expect(sizeForShortEdge(aspect("9:16"), 1080)).toEqual({ width: 1088, height: 1920 });
    expect(sizeForShortEdge(aspect("1:1"), 720)).toEqual({ width: 704, height: 704 });
  });

  it("gives 4:5 its exact image sizes on a grid of 16, apart from every other shape's", () => {
    const post = IMAGE_ASPECTS.find((a) => a.id === "4:5")!;
    expect([0.5, 1, 2, 4, 8].map((mp) => sizeForPixels(post, mp * 1_000_000))).toEqual([
      { width: 640, height: 800 }, { width: 896, height: 1120 }, { width: 1264, height: 1584 },
      { width: 1792, height: 2240 }, { width: 2528, height: 3168 },
    ]);
    // no size step of one shape lights another shape's button, and both portrait post shapes light their own
    for (const shape of IMAGE_ASPECTS) {
      for (const mp of [0.5, 1, 2, 4, 8]) {
        const size = sizeForPixels(shape, mp * 1_000_000);
        const lit = nearestAspect(size.width, size.height, IMAGE_ASPECTS)?.id;
        expect(size.width % 16 + size.height % 16, `${shape.id} ${mp}`).toBe(0);
        expect([shape.id, undefined], `${shape.id} ${mp}`).toContain(lit);
        if (shape.id === "4:5" || shape.id === "3:4") expect(lit, `${shape.id} ${mp}`).toBe(shape.id);
      }
    }
  });

  it("keeps every image shape at every size close enough to read back as itself", () => {
    // On the grid of 64 alone, 16:9 at 0.5 MP was 960 x 512 (5.5 % too wide) and 21:9 was 1088 x 448: no shape lit.
    expect(sizeForPixels(aspect("16:9"), 500_000)).toEqual({ width: 944, height: 528 });
    expect(sizeForPixels(IMAGE_ASPECTS.find((a) => a.id === "21:9")!, 500_000)).toEqual({ width: 1088, height: 464 });
    for (const shape of IMAGE_ASPECTS) {
      for (const mp of [0.5, 1, 2, 4, 8]) {
        const size = sizeForPixels(shape, mp * 1_000_000);
        expect(size.width % 16 + size.height % 16, `${shape.id} ${mp}`).toBe(0);
        expect(nearestAspect(size.width, size.height, IMAGE_ASPECTS)?.id, `${shape.id} ${mp}`).toBe(shape.id);
      }
    }
    // A size that was already close stays on the grid of 64.
    expect(sizeForPixels(aspect("16:9"), 1_000_000)).toEqual({ width: 1344, height: 768 });
  });

  it("offers 4:5 and 3:4 for video on the grid of 64, each read back as itself", () => {
    expect(VIDEO_ASPECTS.map((a) => a.id)).toEqual(["16:9", "9:16", "1:1", "4:5", "3:4", "4:3", "21:9"]);
    const sizes = (id: string) => [480, 720, 1080, 1440, 2160].map((edge) => sizeForShortEdge(aspect(id), edge));
    const video = (id: string) => VIDEO_ASPECTS.find((a) => a.id === id)!;
    expect([480, 720, 1080, 1440, 2160].map((edge) => sizeForShortEdge(video("4:5"), edge))).toEqual([
      { width: 512, height: 640 }, { width: 704, height: 896 }, { width: 1088, height: 1344 },
      { width: 1472, height: 1856 }, { width: 2176, height: 2752 },
    ]);
    expect(sizes("3:4")).toEqual([
      { width: 512, height: 704 }, { width: 704, height: 960 }, { width: 1088, height: 1472 },
      { width: 1472, height: 1984 }, { width: 2176, height: 2880 },
    ]);
    for (const shape of VIDEO_ASPECTS) {
      for (const edge of [480, 720, 1080, 1440, 2160]) {
        const size = sizeForShortEdge(shape, edge);
        expect(nearestAspect(size.width, size.height, VIDEO_ASPECTS)?.id, `${shape.id} ${edge}`).toBe(shape.id);
      }
    }
  });

  it("greys out sizes past the model limits", () => {
    const limit = { maxSide: 2048, maxPixels: 4_194_304 };
    expect(fitsLimit({ width: 2048, height: 2048 }, limit)).toBe(true);
    expect(fitsLimit({ width: 2560, height: 1408 }, limit)).toBe(false);
    expect(fitsLimit({ width: 2048, height: 2112 }, limit)).toBe(false);
    expect(fitsLimit({ width: 512, height: 512 }, { minSide: 768 })).toBe(false);
  });

  it("finds the matching button for the current size", () => {
    expect(nearestAspect(1344, 768, IMAGE_ASPECTS)?.id).toBe("16:9");
    expect(nearestAspect(1000, 1200, IMAGE_ASPECTS)).toBeNull();
    expect(nearestMegapixels(1024, 1024)?.id).toBe("1");
    expect(nearestMegapixels(2048, 2048)?.id).toBe("4");
    expect(nearestVideoResolution(1280, 704)?.id).toBe("hd");
    expect(nearestVideoResolution(768, 512)?.id).toBe("sd");
    expect(nearestVideoResolution(640, 384)).toBeNull();
  });
});
