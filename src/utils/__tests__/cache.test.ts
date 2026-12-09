import { describe, expect, it } from "vitest";
import {
  parseContextK,
  estimateArchFromParams,
  estimateParamsBFromDisk,
  detectBitsPerWeight,
  compareOptionalNumber,
  getCacheFitStatus,
  usableCardGb,
  previewModelControls,
  samePreviewModel,
} from "../cache";

describe("parseContextK()", () => {
  it("parses K suffix", () => {
    expect(parseContextK("8K")).toBe(8);
    expect(parseContextK("32K")).toBe(32);
  });

  it("parses M suffix", () => {
    expect(parseContextK("1M")).toBe(1000);
    expect(parseContextK("0.5M")).toBe(500);
  });

  it("treats bare numbers as tokens and converts to K", () => {
    expect(parseContextK("8192")).toBeCloseTo(8);
    expect(parseContextK("32768")).toBeCloseTo(32);
  });

  it("returns 0 for null/undefined", () => {
    expect(parseContextK(null)).toBe(0);
    expect(parseContextK(undefined)).toBe(0);
    expect(parseContextK("")).toBe(0);
  });
});

describe("estimateArchFromParams()", () => {
  it("returns plausible arch for small models", () => {
    const arch = estimateArchFromParams(1);
    expect(arch.numLayers).toBe(28);
    expect(arch.hiddenSize).toBe(2048);
    // Grouped-query attention, not one KV head per query head.
    expect(arch.numKvHeads).toBe(8);
  });

  it("returns plausible arch for 8B models", () => {
    const arch = estimateArchFromParams(8);
    expect(arch.numLayers).toBe(32);
    expect(arch.hiddenSize).toBe(4096);
  });

  it("returns plausible arch for 70B+ models", () => {
    const arch = estimateArchFromParams(70);
    expect(arch.numLayers).toBe(80);
    expect(arch.hiddenSize).toBe(8192);
  });
});

describe("estimateParamsBFromDisk()", () => {
  it("estimates params from disk size and bits", () => {
    // 4GB at 4 bits/weight ≈ 8B params
    expect(estimateParamsBFromDisk(4, 4)).toBe(8);
  });

  it("returns 0 for missing inputs", () => {
    expect(estimateParamsBFromDisk(0, 4)).toBe(0);
    expect(estimateParamsBFromDisk(4, 0)).toBe(0);
  });
});

describe("detectBitsPerWeight()", () => {
  it("detects N-bit patterns", () => {
    expect(detectBitsPerWeight("Q4_K_M")).toBe(4.5);
    expect(detectBitsPerWeight("3-bit")).toBe(3.5);
    expect(detectBitsPerWeight("8bit")).toBe(8.5);
  });

  it("detects fp16/bf16", () => {
    expect(detectBitsPerWeight("bf16")).toBe(16);
    expect(detectBitsPerWeight("fp16")).toBe(16);
    expect(detectBitsPerWeight("float16")).toBe(16);
  });

  it("detects fp32", () => {
    expect(detectBitsPerWeight("fp32")).toBe(32);
    expect(detectBitsPerWeight("float32")).toBe(32);
  });

  it("defaults to 16 for unknown", () => {
    expect(detectBitsPerWeight("some-model-name")).toBe(16);
  });
});

describe("compareOptionalNumber()", () => {
  it("compares two known numbers ascending", () => {
    expect(compareOptionalNumber(1, 2, 1)).toBeLessThan(0);
    expect(compareOptionalNumber(2, 1, 1)).toBeGreaterThan(0);
    expect(compareOptionalNumber(5, 5, 1)).toBe(0);
  });

  it("compares two known numbers descending", () => {
    expect(compareOptionalNumber(1, 2, -1)).toBeGreaterThan(0);
    expect(compareOptionalNumber(2, 1, -1)).toBeLessThan(0);
  });

  it("sorts nulls after known values", () => {
    expect(compareOptionalNumber(5, null, 1)).toBe(-1);
    expect(compareOptionalNumber(null, 5, 1)).toBe(1);
  });

  it("treats two nulls as equal", () => {
    expect(compareOptionalNumber(null, null, 1)).toBe(0);
    expect(compareOptionalNumber(undefined, undefined, 1)).toBe(0);
  });
});

describe("getCacheFitStatus()", () => {
  it("calls out full context cache pressure separately from model loading", () => {
    const status = getCacheFitStatus(60, 48.1, 128, 0);
    expect(status.label).toBe("Full context may not fit");
    expect(status.advice).toContain("model can load");
    expect(status.advice).toContain("full native f16 cache");
  });

  it("only says model weights are the problem when weights exceed usable RAM", () => {
    const status = getCacheFitStatus(8, 110, 128, 0);
    expect(status.label).toBe("Model may not fit");
    expect(status.advice).toContain("Model weights alone exceed");
  });

  it("keeps ordinary headroom as a success", () => {
    const status = getCacheFitStatus(10, 20, 128, 0);
    expect(status.label).toBe("Fits easily");
    expect(status.advice).toBeNull();
  });

  it("judges a GGUF on an NVIDIA card by what the card holds, not system RAM", () => {
    // A 30 GB dense model on a 24 GB card in a 64 GB PC read "Fits easily" when only the cache met the card.
    const tooBig = getCacheFitStatus(2, 30, 64, 0, 24, 31.5);
    expect(tooBig.label).toBe("Too big for the card");
    expect(tooBig.advice).toContain("31.5 GB on the 24 GB card");
    expect(getCacheFitStatus(2, 30, 64, 0, 24, 22).label).toBe("Tight fit");
    // A file larger than the card still fits when its embeddings or experts stay in system RAM.
    expect(getCacheFitStatus(0.2, 36, 64, 0, 24, 18).label).toBe("Fits easily");
  });
});

describe("the card fit rule, shared with the pre-load memory check", () => {
  // The owner's case: Qwen4-35B-A3B at q8_0 32K with speculative decoding and every expert on the GPU, 22.4 GB on a
  // 24 GB RTX 4090 with 23.0 GB free. The whole-card rule said "Tight fit" while the check warned before loading.
  const memory = { kind: "vram", freeGb: 23.0, reclaimableGb: 0 };

  it("is free memory plus what a loaded chat model gives back, less llama.cpp's 1 GB", () => {
    expect(usableCardGb({ memory })).toBeCloseTo(22.0);
    expect(usableCardGb({ memory: { ...memory, freeGb: 18.0, reclaimableGb: 5.7 } })).toBeCloseTo(22.7);
    expect(usableCardGb({ memory: { kind: "vram", freeGb: null }, moeOffload: { freeGpuGb: 22.7 } })).toBeCloseTo(21.7);
    expect(usableCardGb({ memory: { kind: "vram", freeGb: null } })).toBeNull();
    expect(usableCardGb({ memory: { kind: "metal", freeGb: null } })).toBeNull();
  });

  it("says it will not fit in the free memory now over the usable figure, with the numbers", () => {
    const status = getCacheFitStatus(0.5, 33.5, 64, 8, 24, 22.4, 22.0);
    expect(status.label).toBe("Won't fit in free memory now");
    expect(status.className).toBe("warning");
    expect(status.advice).toContain("about 22.4 GB on the card, and 22.0 GB is usable now");
    expect(status.advice).toContain("1.0 GB llama.cpp keeps spare");
  });

  it("is tight from 85 % of the usable figure and fits easily below, as the check's verdict", () => {
    expect(getCacheFitStatus(0.5, 33.5, 64, 8, 24, 21.0, 22.0).label).toBe("Tight fit");
    expect(getCacheFitStatus(0.5, 33.5, 64, 8, 24, 18.6, 22.0).label).toBe("Fits easily");
  });

  it("keeps Too big for the card over the whole card, and the whole-card rule when free is unknown", () => {
    expect(getCacheFitStatus(0.5, 40, 64, 8, 24, 31.5, 22.0).label).toBe("Too big for the card");
    expect(getCacheFitStatus(0.5, 33.5, 64, 8, 24, 22.4, null).label).toBe("Tight fit");
  });
});

describe("previewModelControls()", () => {
  it("carries the model path and repo next to the fallback guess", () => {
    const controls = previewModelControls(1.7, "/models/bonsai", "prism-ml/Bonsai-1.7B-gguf");
    expect(controls.modelPath).toBe("/models/bonsai");
    expect(controls.modelRepo).toBe("prism-ml/Bonsai-1.7B-gguf");
    expect(controls.numKvHeads).toBe(8);
  });

  it("treats a different path as a different model", () => {
    const a = previewModelControls(1.7, "/models/a", null);
    expect(samePreviewModel(a, previewModelControls(1.7, "/models/a", null))).toBe(true);
    expect(samePreviewModel(a, previewModelControls(1.7, "/models/b", null))).toBe(false);
  });
});
