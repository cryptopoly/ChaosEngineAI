import i18next from "i18next";
import { afterEach, describe, expect, it } from "vitest";
import deStudio from "../../locales/de/studio.json";
import { imageDiscoverMemoryEstimate } from "../images";
import { assessVideoGenerationSafety, videoDiscoverMemoryEstimate, videoRuntimeErrorStatus } from "../videos";
import { parseResolution, runDevice, settingsReason, sizeForMemoryEstimate } from "../memoryBudget";

describe("the memory check in the app's language (FE-6)", () => {
  afterEach(async () => void (await i18next.changeLanguage("en")));

  it("says why the settings are a risk without English words in it", async () => {
    const gb = { peak: 30.2, model: 8.5, attention: 21.7, budget: 21.6, total: 24 };
    expect(settingsReason("danger", "cuda", gb)).toBe(
      "These settings would need around 30 GB of peak memory (model ≈ 8.5 GB + attention ≈ 22 GB) — above what this GPU can safely allocate (~22 GB of 24 GB total). Generation is likely to crash the backend.",
    );
    expect(settingsReason("caution", "cpu", { ...gb, model: 0 })).toBe(
      "These settings need around 30 GB of peak memory — close to the safe limit on CPU generation (~22 GB of 24 GB total). Generation may run slowly or fail.",
    );
    i18next.addResourceBundle("de", "studio", deStudio, true, true);
    await i18next.changeLanguage("de");
    const said = settingsReason("danger", "cuda", gb);
    expect(said).toContain("Modell ≈ 8,5 GB");
    expect(said).not.toMatch(/this GPU|These settings/);
    const row = { sizeGb: 8, recommendedResolution: "1024x1024", defaultDurationSeconds: 4 };
    expect(imageDiscoverMemoryEstimate(row as never)?.title).toMatch(/^Geschätzte Spitze/);
    expect(videoDiscoverMemoryEstimate(row as never)?.title).toContain("33 Bildern");
    expect(videoRuntimeErrorStatus(new TypeError("Load failed")).message).toMatch(/^Die Video-Laufzeit/);
    const clip = assessVideoGenerationSafety({ width: 1920, height: 1088, numFrames: 257, device: "mps", deviceMemoryGb: 32 });
    expect(clip.suggestion?.label).toMatch(/ · \d+ Bild(er)?$/);
  });
});

describe("what the picture and clip estimates share", () => {
  it("takes the device the backend names, and guesses only without one", () => {
    expect(runDevice("cuda:0")).toEqual({ effectiveDevice: "cuda", effectiveDeviceWasInferred: false });
    expect(runDevice("CPU")).toEqual({ effectiveDevice: "cpu", effectiveDeviceWasInferred: false });
    expect(runDevice(null).effectiveDeviceWasInferred).toBe(true);
  });

  it("counts the catalogue's size before the Hub's", () => {
    expect(sizeForMemoryEstimate({ sizeGb: 7, coreWeightsGb: 21, repoSizeGb: 40 })).toBe(7);
    expect(sizeForMemoryEstimate({ sizeGb: 0, coreWeightsGb: null, onDiskGb: 12, repoSizeGb: 40 })).toBe(12);
    expect(sizeForMemoryEstimate({})).toBe(0);
  });

  it("reads a size out of a text, or keeps the fallback", () => {
    const fallback = { width: 832, height: 480 };
    expect(parseResolution("768 × 512 px", fallback)).toEqual({ width: 768, height: 512 });
    expect(parseResolution("any", fallback)).toBe(fallback);
  });
});
