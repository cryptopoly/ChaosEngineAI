import { describe, expect, it } from "vitest";
import type { TFunction } from "i18next";
import en from "../../locales/en/studio.json";
import { shapeUse } from "../shapeUse";

const t = ((_key: string, options: { defaultValue: string }) => options.defaultValue) as unknown as TFunction<"studio">;

describe("shapeUse", () => {
  it("says what each social shape is for, in the words of the English catalogue", () => {
    expect(["16:9", "9:16", "4:5", "3:4", "1:1"].map((id) => shapeUse(t, id))).toEqual([
      en.shapeUse.wide, en.shapeUse.stories, en.shapeUse.post, en.shapeUse.postTaller, en.shapeUse.square,
    ]);
    expect(shapeUse(t, "9:16")).toBe("Stories and short videos");
    expect(shapeUse(t, "4:5")).toBe("Portrait post");
    expect(shapeUse(t, "3:4")).toBe("Portrait post, taller");
  });

  it("has nothing to say about a shape with no everyday use", () => {
    expect(shapeUse(t, "21:9")).toBeNull();
    expect(shapeUse(t, "3:2")).toBeNull();
  });
});
