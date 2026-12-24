import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { GpuBundleJobState } from "../../api";
import installSource from "../../features/video/installActions.ts?raw";
import lifecycleSource from "../../features/video/modelLifecycle.ts?raw";
import { formatGpuBundleLabel } from "../../hooks/installLabels";
import imageSource from "../../hooks/useImageState.ts?raw";
import videoSource from "../../hooks/useVideoState.ts?raw";
import { changeLocale } from "../../i18n";
import { gpuRestartText, gpuStartLabel, gpuUnreadLabel, loadingModelLabel, trackedFamilyName, unloadingModelLabel } from "../busyLabels";

// IMG-22: what the picture and clip hooks say while they work was English in every language.
describe("busy texts in the person's language", () => {
  beforeAll(() => changeLocale("de"));
  afterAll(() => changeLocale("en"));

  it("are translated, with the model's name", () => {
    expect(loadingModelLabel("image", "FLUX")).toBe("FLUX wird in den Speicher geladen…");
    expect(unloadingModelLabel("video", undefined)).toBe("das Videomodell wird aus dem Speicher entfernt…");
    expect([gpuStartLabel(), gpuUnreadLabel(), gpuRestartText(), trackedFamilyName()].join(" ")).not.toMatch(/install in progress|starting|restart|tracked/i);
    const job = { phase: "downloading", packageCurrent: "torch", packageIndex: 2, packageTotal: 9, percent: 41.6, message: "" } as unknown as GpuBundleJobState;
    expect(formatGpuBundleLabel(job)).toBe("Das GPU-Paket wird installiert: torch (2/9, 42 %)");
  });

  it("and none is written into the code of the hooks", () => {
    for (const source of [imageSource, videoSource, installSource, lifecycleSource]) {
      expect(source).not.toMatch(/set(?:Image|Video)BusyLabel\(\s*["'`]/);
      expect(source).not.toMatch(/\?\s*`[A-Z][a-z]+ /);
    }
  });
});
