import { describe, expect, it } from "vitest";
import { IMAGE_ASPECTS } from "../../../utils/sizePresets";
import { offerSizes, splitSizeOffers } from "../imageStudioSizes";

const SQUARE = IMAGE_ASPECTS.find((aspect) => aspect.id === "1:1")!;
const LIMIT = { maxSide: 4096 };
/** Square offers where a size over `megapixels` does not fit this computer's memory. */
const offers = (megapixels: number, limit: { maxSide: number; minSide?: number } = LIMIT) =>
  offerSizes(SQUARE, limit, (size) => size.width * size.height > megapixels * 1_100_000);
const ids = (list: Array<{ id: string }>) => list.map((offer) => offer.id);
const sizeOf = (id: string) => {
  const offer = offers(100).find((item) => item.id === id)!;
  return { width: offer.width, height: offer.height };
};

describe("splitSizeOffers (D0174)", () => {
  it("everything fits: every size on the first row, nothing under Larger sizes, no note", () => {
    const split = splitSizeOffers(offers(100), sizeOf("1"));
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2", "4", "8"]);
    expect(split.larger).toEqual([]);
    expect(split.note).toBeNull();
    expect(split.activeId).toBe("1");
  });

  it("some fit: the sizes that run on the first row, only bigger ones under Larger sizes", () => {
    const split = splitSizeOffers(offers(2), sizeOf("1"));
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2"]);
    expect(ids(split.larger)).toEqual(["4", "8"]);
    expect(split.note).toBe("needMemory");
    const largestFirst = Math.max(...split.firstRow.map((offer) => offer.width * offer.height));
    for (const offer of split.larger) expect(offer.width * offer.height).toBeGreaterThan(largestFirst);
  });

  it("none fit: the normal sizes stay on the first row and no smaller size is called larger", () => {
    const split = splitSizeOffers(offers(0), sizeOf("8"));
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2", "4", "8"]);
    expect(split.larger).toEqual([]);
    expect(split.note).toBeNull();
    expect(split.activeId).toBe("8");
  });

  it("a current size under Larger sizes is marked there and is not added to the first row", () => {
    const split = splitSizeOffers(offers(2), sizeOf("8"));
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2"]);
    expect(ids(split.larger)).toEqual(["4", "8"]);
    expect(split.activeId).toBe("8");
  });

  it("a current size outside the presets marks no button and adds none", () => {
    const split = splitSizeOffers(offers(2), { width: 1000, height: 1000 });
    expect(split.activeId).toBeNull();
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2"]);
    expect(ids(split.larger)).toEqual(["4", "8"]);
  });

  it("the model's own limit leaves sizes out with its own note, never under Larger sizes", () => {
    const split = splitSizeOffers(offers(100, { maxSide: 1536 }), sizeOf("1"));
    expect(ids(split.firstRow)).toEqual(["0.5", "1", "2"]);
    expect(split.larger).toEqual([]);
    expect(split.note).toBe("overLimit");
  });
});
