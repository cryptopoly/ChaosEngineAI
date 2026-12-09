import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { emptyLaunchPreferences } from "../../defaults";
import type { PreviewMetrics } from "../../types";
import { SliderField } from "../SliderField";
import { LAUNCH_PRESETS, activePresetId, cacheBudgetGb, presetContext, presetContexts, presetExpertShare, presetSpeculative } from "../runtimeControlsData";
import { EXPERT_RAM_NOTE_SHARE, EXPERT_RAM_WARN_SHARE } from "../performancePreviewNotes";

const preset = (id: string) => LAUNCH_PRESETS.find((p) => p.id === id)!;
type BudgetPreview = Parameters<typeof cacheBudgetGb>[0];
const preview = (overrides: Partial<PreviewMetrics>): BudgetPreview =>
  ({ optimizedCacheGb: 0, diskSizeGb: 10, moeOffload: null, cardNeed: null, ...overrides }) as unknown as BudgetPreview;

describe("launch presets", () => {
  it("move the context, KV type, max tokens, temperature, speculative decoding and Vision apart", () => {
    const table = LAUNCH_PRESETS.map((p) => [p.id, p.kvBits, p.contexts, p.values.maxTokens, p.values.temperature, p.speculative, p.vision]);
    expect(table).toEqual([
      ["quality", 0, [131072, 65536, 32768, 16384], 16384, 0.6, undefined, undefined],
      ["balanced", 8, [65536, 32768, 16384], 4096, 0.7, "on", undefined],
      ["speed", 0, [32768, 16384], 2048, undefined, "on", false],
      ["memory", 4, [16384, 8192, 4096], undefined, undefined, "off", false],
    ]);
  });

  it("let a few experts wait in system RAM for the window, below the preview's note, and Max Quality more, below its warning", () => {
    for (const p of LAUNCH_PRESETS) {
      expect(presetExpertShare(p)).toBeLessThan(p.id === "quality" ? EXPERT_RAM_WARN_SHARE : EXPERT_RAM_NOTE_SHARE);
      expect(presetExpertShare(p)).toBeGreaterThan(0);
    }
  });

  it("turn speculative decoding on only where the model has a lane for it", () => {
    expect(presetSpeculative(preset("speed"), true)).toBe(true);
    expect(presetSpeculative(preset("speed"), false)).toBeNull();
    expect(presetSpeculative(preset("memory"), true)).toBe(false);
    expect(presetSpeculative(preset("memory"), false)).toBe(false);
    expect(presetSpeculative(preset("quality"), true)).toBeNull();
  });

  it("take the largest window whose cache fits the memory left, and never one above the model's", () => {
    // 1 GB of f16 cache per 8K tokens.
    const f16 = 1 / 8192;
    expect(presetContext(preset("quality"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 20, kvBits: 0 })).toBe(131072);
    expect(presetContext(preset("quality"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 9, kvBits: 0 })).toBe(65536);
    expect(presetContext(preset("quality"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 0.5, kvBits: 0 })).toBe(16384);
    // q8_0 halves the cache, so the same budget holds twice the window.
    expect(presetContext(preset("balanced"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 4, kvBits: 8 })).toBe(65536);
    expect(presetContext(preset("balanced"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 2, kvBits: 8 })).toBe(32768);
    expect(presetContext(preset("balanced"), { maxContext: 1_048_576, f16CacheGbPerToken: f16, budgetGb: 2, kvBits: 0 })).toBe(16384);
    expect(presetContexts(preset("quality"), 40960)).toEqual([40960, 32768, 16384]);
  });

  it("stay at 32K or below when the memory is unknown", () => {
    expect(presetContext(preset("quality"), { maxContext: 1_048_576, f16CacheGbPerToken: null, budgetGb: null, kvBits: 0 })).toBe(32768);
    expect(presetContext(preset("speed"), { maxContext: 1_048_576, f16CacheGbPerToken: null, budgetGb: null, kvBits: 0 })).toBe(32768);
    expect(presetContext(preset("memory"), { maxContext: 1_048_576, f16CacheGbPerToken: null, budgetGb: null, kvBits: 4 })).toBe(16384);
  });

  it("count a loaded chat model's card memory as free, and a quarter of the experts in RAM for Max Quality", () => {
    const vram = { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 17.5, reclaimableGb: 5.7 } as PreviewMetrics["memory"];
    expect(cacheBudgetGb(preview({ memory: vram, diskSizeGb: 10 }), { availableMemoryGb: 40 })).toBeCloseTo(17.5 + 5.7 - 1 - 10);
    const moeOffload = { allGpuGb: 22, expertGb: 16 } as PreviewMetrics["moeOffload"];
    const moe = preview({ memory: vram, moeOffload, optimizedCacheGb: 2 });
    expect(cacheBudgetGb(moe, { availableMemoryGb: 40 })).toBeCloseTo(22.2 - 20);
    expect(cacheBudgetGb(moe, { availableMemoryGb: 40, expertShare: 0.25 })).toBeCloseTo(22.2 - 16);
  });

  it("use the GPU limit on a Mac and the usable RAM elsewhere, and nothing without a memory reading", () => {
    const metal = { kind: "metal", limitGb: 48, totalGb: 64, freeGb: null } as PreviewMetrics["memory"];
    expect(cacheBudgetGb(preview({ memory: metal, diskSizeGb: 18 }), { availableMemoryGb: 40 })).toBe(22);
    const ram = { kind: "ram", limitGb: 64, totalGb: 64, freeGb: null } as PreviewMetrics["memory"];
    expect(cacheBudgetGb(preview({ memory: ram, diskSizeGb: 18 }), { availableMemoryGb: 40 })).toBe(22);
    expect(cacheBudgetGb(preview({ memory: null }), { availableMemoryGb: 40 })).toBeNull();
  });

  it("are shown as chosen when the settings match one, KV type included for the native cache", () => {
    const quality = { ...emptyLaunchPreferences, ...preset("quality").values, contextTokens: 65536, cacheBits: 0 };
    expect(activePresetId(quality, { nativeKv: true })).toBe("quality");
    expect(activePresetId({ ...quality, cacheBits: 8 }, { nativeKv: true })).toBeNull();
    expect(activePresetId({ ...quality, contextTokens: 50000 })).toBeNull();
    const memory = { ...emptyLaunchPreferences, ...preset("memory").values, contextTokens: 4096, cacheBits: 4, speculativeDecoding: false };
    expect(activePresetId(memory, { nativeKv: true })).toBe("memory");
    expect(activePresetId({ ...memory, vision: true }, { nativeKv: true })).toBeNull();
    expect(activePresetId({ ...memory, speculativeDecoding: true }, { nativeKv: true })).toBeNull();
  });

  it("match speculative decoding only where the model has a lane for it", () => {
    const speed = { ...emptyLaunchPreferences, ...preset("speed").values, contextTokens: 32768, cacheBits: 0, vision: false };
    expect(activePresetId({ ...speed, speculativeDecoding: true }, { nativeKv: true, speculativeSupported: true })).toBe("speed");
    expect(activePresetId({ ...speed, speculativeDecoding: false }, { nativeKv: true, speculativeSupported: true })).toBeNull();
    // No lane: the switch is not offered, so its value does not decide the match.
    expect(activePresetId({ ...speed, speculativeDecoding: false }, { nativeKv: true, speculativeSupported: false })).toBe("speed");
    expect(activePresetId({ ...speed, speculativeDecoding: true, vision: true }, { nativeKv: true, speculativeSupported: true })).toBeNull();
  });
});

describe("slider info", () => {
  it("shows an (i) button with the setting's note closed until it is pressed", () => {
    const html = renderToStaticMarkup(
      <SliderField label="Context" value={8192} min={2048} max={32768} step={1024} onChange={() => undefined}
        infoTitle="About this setting" info={<p>How many tokens the model sees.</p>} />,
    );
    expect(html).toContain('aria-label="About this setting"');
    expect(html).toContain('aria-expanded="false"');
    expect(html).not.toContain("How many tokens the model sees.");
  });

  it("shows no button for a slider without a note", () => {
    const html = renderToStaticMarkup(<SliderField label="Context" value={8192} min={2048} max={32768} step={1024} onChange={() => undefined} />);
    expect(html).not.toContain("slider-field__info-btn");
  });
});
