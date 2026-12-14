import type { TFunction } from "i18next";

/** What a shape is for, in a few words. Null for a shape that has no everyday use to name. */
export function shapeUse(t: TFunction<"studio">, id: string): string | null {
  switch (id) {
    case "16:9":
      return t("shapeUse.wide", { defaultValue: "Widescreen" });
    case "9:16":
      return t("shapeUse.stories", { defaultValue: "Stories and short videos" });
    case "4:5":
      return t("shapeUse.post", { defaultValue: "Portrait post" });
    case "3:4":
      return t("shapeUse.postTaller", { defaultValue: "Portrait post, taller" });
    case "1:1":
      return t("shapeUse.square", { defaultValue: "Square post" });
    default:
      return null;
  }
}
