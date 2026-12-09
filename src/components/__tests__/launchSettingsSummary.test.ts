import { describe, expect, it } from "vitest";
import { emptyLaunchPreferences } from "../../defaults";
import { cacheLabel, contextLabel, launchDefaultsFor, launchSettingsChanged } from "../launchSettingsSummary";

describe("launch settings summary", () => {
  it("counts nothing for the app's defaults", () => {
    expect(launchSettingsChanged(emptyLaunchPreferences)).toBe(0);
  });

  it("counts each value that differs, and a chosen experts-in-RAM value", () => {
    const settings = { ...emptyLaunchPreferences, contextTokens: 65536, cacheStrategy: "turboquant", cacheBits: 3 };
    // The cache is one choice, whatever its bits and FP16 layers.
    expect(launchSettingsChanged(settings)).toBe(2);
    expect(launchSettingsChanged({ ...settings, fp16Layers: 4 })).toBe(2);
    expect(launchSettingsChanged(settings, null, 12)).toBe(3);
    expect(launchSettingsChanged({ ...emptyLaunchPreferences, vision: true })).toBe(1);
    // The backend's own default (no FP16 layers) is not a change.
    expect(launchSettingsChanged({ ...emptyLaunchPreferences, fp16Layers: 0 })).toBe(0);
  });

  it("does not count a context that was only held to the model's own window", () => {
    expect(launchDefaultsFor(4096).contextTokens).toBe(4096);
    expect(launchSettingsChanged({ ...emptyLaunchPreferences, contextTokens: 4096 }, 4096)).toBe(0);
    expect(launchSettingsChanged({ ...emptyLaunchPreferences, contextTokens: 4096 }, 32768)).toBe(1);
  });

  it("labels the cache and the context", () => {
    const strategies = [{ id: "native", name: "Native f16" }, { id: "turboquant", name: "TurboQuant" }];
    expect(cacheLabel(emptyLaunchPreferences, strategies)).toBe("Native f16");
    expect(cacheLabel({ ...emptyLaunchPreferences, cacheStrategy: "turboquant", cacheBits: 3 }, strategies)).toBe("TurboQuant 3-bit");
    expect(cacheLabel({ ...emptyLaunchPreferences, cacheStrategy: "other" }, undefined)).toBe("other");
    expect(cacheLabel({ ...emptyLaunchPreferences, cacheBits: 8 }, strategies)).toBe("Native q8_0");
    expect(launchSettingsChanged({ ...emptyLaunchPreferences, cacheBits: 8 })).toBe(1);
    expect(contextLabel(8192)).toBe("8K");
    expect(contextLabel(512)).toBe("512");
  });
});
