import i18next from "i18next";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import deCommon from "../../locales/de/common.json";
import { runMessage, saidText } from "../saidText";

const texts = (over: Record<string, string>) => ({ saidTest: over });

beforeEach(() => {
  i18next.addResourceBundle("en", "studio", texts({
    peak: "Peak memory about {gb} GB", slow: "{reason}. Slow", files: "{n, plural, one {# file} other {# files}}", waits: "{name} waits.",
  }), true, true);
});

afterEach(async () => {
  i18next.removeResourceBundle("de", "studio");
  await i18next.changeLanguage("en");
});

const german = async () => {
  i18next.addResourceBundle("de", "studio", texts({
    peak: "Spitzenspeicher etwa {gb} GB", slow: "{reason}. Langsam", files: "{n, plural, one {# Datei} other {# Dateien}}",
  }));
  await i18next.changeLanguage("de");
};

describe("a sentence of the backend", () => {
  it("is said in the app's language, its figures in that language's form", async () => {
    await german();
    expect(saidText("studio:saidTest.", { key: "peak", gb: 46.1 }, "Peak memory about 46.1 GB")).toBe("Spitzenspeicher etwa 46,1 GB");
    expect(saidText("studio:saidTest.", { key: "files", n: 1 }, "1 file")).toBe("1 Datei");
    expect(saidText("studio:saidTest.", { key: "files", n: 1024 }, "1,024 files")).toBe("1.024 Dateien");
  });

  it("says the sentence inside a sentence in that language too", async () => {
    await german();
    expect(saidText("studio:saidTest.", { key: "slow", reason: { key: "peak", gb: 9 } }, "x")).toBe("Spitzenspeicher etwa 9 GB. Langsam");
  });

  it("says several one after the other", async () => {
    await german();
    expect(saidText("studio:saidTest.", [{ key: "peak", gb: 9 }, { key: "files", n: 2 }], "x")).toBe("Spitzenspeicher etwa 9 GB 2 Dateien");
  });

  it("stays the backend's English where the app has no words for it: an older or a newer backend", async () => {
    await german();
    const english = "It's 9 GB in {this} sentence.";
    for (const say of [undefined, null, "peak", {}, { key: "unheardOf" }, { key: "slow", reason: { key: "unheardOf" } }, [], [{ key: "peak", gb: 9 }, { key: "unheardOf" }]]) {
      expect(saidText("studio:saidTest.", say, english), JSON.stringify(say)).toBe(english);
    }
  });

  it("is English where the language has no translation yet, and a name with braces is left alone", async () => {
    await german();
    expect(saidText("studio:saidTest.", { key: "waits", name: "Clip {1}" }, "x")).toBe("Clip {1} waits.");
  });
});

describe("the line of a running clip", () => {
  afterEach(() => i18next.removeResourceBundle("de", "common"));

  it("is in the app's language with its take, and the engine's own words where it has no key", async () => {
    i18next.addResourceBundle("de", "common", deCommon);
    await i18next.changeLanguage("de");
    const say = { key: "takeOf", n: 2, total: 3, rest: { key: "decodingVideo" } };
    expect(runMessage({ message: "Take 2 of 3: Decoding video", say })).toBe("Take 2 von 3: Video wird dekodiert");
    expect(runMessage({ message: "Loading FLUX.1-dev", say: { key: "loading", name: "FLUX.1-dev" } })).toBe("FLUX.1-dev wird geladen");
    expect(runMessage({ message: "Loading checkpoint shards: 50%", say: null })).toBe("Loading checkpoint shards: 50%");
  });
});
