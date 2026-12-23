import i18next from "i18next";
import { afterEach, describe, expect, it } from "vitest";
import { readErrorDetail } from "../../api";
import de from "../../locales/de/studio.json";
import { memoryRefusalText } from "../memoryRefusal";

const refusal = (say: unknown) => new Response(
  JSON.stringify({ detail: { message: "FLUX.1 Dev needs about 24 GB of free memory to load, but only 9.5 GB is available.", localized: "FLUX.1 Dev needs about 24 GB", locale: "en", say } }),
  { status: 503 },
);
const SHORT = { key: "modelFree", name: "FLUX.1 Dev", need: 24, free: 9.5 };

afterEach(async () => {
  i18next.removeResourceBundle("de", "studio");
  await i18next.changeLanguage("en");
});

describe("a run refused for lack of memory", () => {
  it("is said in the app's language, with the figures", async () => {
    expect(await readErrorDetail(refusal(SHORT), "x")).toBe(
      "FLUX.1 Dev needs about 24 GB of free memory, but only 9.5 GB is free. Close other apps, unload the other models, or choose a smaller one.");
    i18next.addResourceBundle("de", "studio", de);
    await i18next.changeLanguage("de");
    expect(await readErrorDetail(refusal(SHORT), "x")).toMatch(/^FLUX\.1 Dev braucht etwa 24 GB freien Speicher, frei sind aber nur 9\.5 GB\./);
  });

  it("has a sentence for every kind of refusal, with every figure in it", () => {
    const size = { name: "Wan", width: 1920, height: 1080, need: 40, free: 20.5, total: 32, fitWidth: 1280, fitHeight: 704 };
    for (const [say, parts] of [
      [{ key: "modelTotal", name: "Wan", need: 90, total: 64 }, ["Wan", "90 GB", "64 GB"]],
      [{ ...size, key: "sizeTotal" }, ["1920x1080", "Wan", "40 GB", "32 GB", "1280x704"]],
      [{ ...size, key: "sizeFree" }, ["1920x1080", "Wan", "40 GB", "20.5 GB", "1280x704"]],
      [{ ...size, key: "sizeCard" }, ["1920x1080", "40 GB", "graphics card", "20.5 GB", "1280x704"]],
      [{ key: "low", name: null, need: 6, free: 2.5 }, ["2.5 GB", "6 GB"]],
      [{ key: "pressure", name: null, percent: 96 }, ["96%"]],
      [{ ...SHORT, name: null }, ["This model needs about 24 GB"]],
    ] as const) {
      const said = memoryRefusalText(say);
      for (const part of parts) expect(said).toContain(part);
      expect(said).not.toMatch(/[{}]/);
    }
  });

  it("keeps the backend's own sentence for any other error", async () => {
    expect(memoryRefusalText(undefined)).toBeNull();
    expect(await readErrorDetail(refusal({ key: "of-a-newer-backend" }), "x")).toBe("FLUX.1 Dev needs about 24 GB");
    expect(await readErrorDetail(refusal(undefined), "x")).toBe("FLUX.1 Dev needs about 24 GB");
  });
});
