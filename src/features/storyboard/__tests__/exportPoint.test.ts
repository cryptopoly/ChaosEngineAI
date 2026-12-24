import i18next from "i18next";
import { afterEach, describe, expect, it } from "vitest";
import de from "../../../locales/de/studio.json";
import ja from "../../../locales/ja/studio.json";
import ru from "../../../locales/ru/studio.json";
import type { StoryboardReadinessItem } from "../../../types";
import { exportPointText } from "../exportPoint";

const item = (code: string, over: Partial<StoryboardReadinessItem> = {}) =>
  ({ code, message: `${code} in English`, shotIds: [], action: null, data: {}, ...over }) as StoryboardReadinessItem;

const speak = async (language: string, texts: object) => {
  i18next.addResourceBundle(language, "studio", texts);
  await i18next.changeLanguage(language);
};

describe("a point of the export check in the app's language", () => {
  afterEach(async () => {
    for (const language of ["de", "ja", "ru"]) i18next.removeResourceBundle(language, "studio");
    await i18next.changeLanguage("en");
  });

  it("is worded from its code and its figures", async () => {
    await speak("de", de);
    expect(exportPointText(item("song-length", { data: { filmSeconds: 61.6, songSeconds: 58 } }))).toBe("Der Film dauert 1:02, der Song 0:58.");
    expect(exportPointText(item("missing-clips", { shotIds: ["a"], data: { total: 8 } }))).toBe("1 von 8 Shots hat keinen Clip und wird ausgelassen.");
    expect(exportPointText(item("failed-shots", { shotIds: ["a", "b"], action: "make-clips" }))).toBe("2 Clips wurden nicht erstellt.");
    expect(exportPointText(item("failed-shots", { shotIds: ["a"], action: "open-storyboard" }))).toBe("1 Bild wurde nicht erstellt.");
    expect(exportPointText(item("lipsync-gap", { shotIds: ["a"], data: { reason: "too-short", number: 3, seconds: 1.5, min: 2, max: 7.6 } })))
      .toBe("Shot 3 dauert 1,5 s; ein Shot mit Lippensynchronisation braucht mindestens 2 s. Er ist nicht lippensynchron.");
    expect(exportPointText(item("no-clips"))).toBe("Noch kein Shot hat einen Clip, daher gibt es nichts zu exportieren.");
  });

  it("says one or both things about a song's lines", async () => {
    await speak("ja", ja);
    expect(exportPointText(item("song-lines", { data: { lines: 3, voices: 0, beds: 1 } })))
      .toBe("曲の歌詞のうち 3 行が、セリフとしても入っています。曲の下で環境音が流れます。");
    expect(exportPointText(item("song-lines", { data: { lines: 0, voices: 0, beds: 1 } }))).toBe("曲の下で環境音が流れます。");
  });

  it("counts the Russian way", async () => {
    await speak("ru", ru);
    const changed = (n: number) => exportPointText(item("stale-shots", { shotIds: Array.from({ length: n }, (_, i) => String(i)) }));
    expect([1, 3, 5].map(changed)).toEqual(["1 шот изменён после создания.", "3 шота изменены после создания.", "5 шотов изменены после создания."]);
  });

  it("stays the backend's sentence for a code we do not know and when a figure is missing", async () => {
    await speak("de", de);
    expect(exportPointText(item("new-code"))).toBe("new-code in English");
    expect(exportPointText(item("missing-clips", { shotIds: ["a"] }))).toBe("missing-clips in English");
    expect(exportPointText(item("lipsync-gap", { shotIds: ["a"], data: { reason: "locked" } }))).toBe("lipsync-gap in English");
    expect(exportPointText(item("song-lines"))).toBe("song-lines in English");
  });
});
