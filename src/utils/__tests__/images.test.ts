import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ImageModelVariant } from "../../types";
import { assessImageGenerationSafety, hasImageNote, imageDiscoverMemoryEstimate, imageRuntimeKind } from "../images";

// imageDiscoverMemoryEstimate calls assessImageGenerationSafety with
// device=null, which falls through to inferDeviceFromHostPlatform().
// That helper reads navigator.userAgentData.platform and returns
// "mps" on macOS, "cuda" elsewhere. The expected values in the
// imageDiscoverMemoryEstimate describe block below were calibrated for
// the MPS path (FLUX text encoders, MPS runtime overhead, MPS-specific
// runtimeFootprint overrides), so we pin the host to macOS for the
// duration of those tests. CI runs on Linux runners where the
// inference would otherwise return "cuda" and produce different numbers.
function pinHostPlatformToMac(): void {
  vi.stubGlobal("navigator", {
    userAgentData: { platform: "macOS" },
    platform: "MacIntel",
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
  });
}

describe("assessImageGenerationSafety()", () => {
  it("does not block standard FLUX 1024px generation on a 64 GB MPS Mac", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 23.7,
      repo: "black-forest-labs/FLUX.1-schnell",
    });

    expect(result.riskLevel).toBe("safe");
    expect(result.effectiveDevice).toBe("mps");
    expect(result.modelFootprintGb).toBeCloseTo(17.775, 3);
  });

  it("still warns hard for standard FLUX on a 16 GB MPS Mac", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "mps",
      deviceMemoryGb: 16,
      baseModelFootprintGb: 23.7,
      repo: "black-forest-labs/FLUX.1-schnell",
    });

    expect(result.riskLevel).toBe("danger");
    expect(result.reason).toMatch(/Apple Silicon \(MPS\)/);
    expect(result.suggestion).toBeNull();
  });

  it("flags 2K FLUX on 64 GB MPS because attention dominates", () => {
    const result = assessImageGenerationSafety({
      width: 2048,
      height: 2048,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 23.7,
      repo: "black-forest-labs/FLUX.1-schnell",
    });

    expect(result.riskLevel).toBe("danger");
    expect(result.reason).toMatch(/peak memory/);
    expect(result.suggestion?.width).toBeLessThan(2048);
  });

  it("uses CUDA FLUX offload assumptions on dedicated GPUs", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "cuda",
      deviceMemoryGb: 24,
      baseModelFootprintGb: 23.7,
      repo: "black-forest-labs/FLUX.1-dev",
    });

    expect(result.riskLevel).toBe("safe");
    expect(result.effectiveDevice).toBe("cuda");
    expect(result.reason).toBeNull();
  });

  it("does not apply FLUX runtime discounts to non-FLUX CUDA models", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "cuda",
      deviceMemoryGb: 8,
      baseModelFootprintGb: 16.5,
      repo: "stabilityai/stable-diffusion-3.5-large-turbo",
    });

    expect(result.riskLevel).toBe("danger");
    expect(result.reason).toMatch(/this GPU/);
  });

  it("keeps CPU warnings labelled as CPU generation", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "cpu",
      deviceMemoryGb: 16,
      baseModelFootprintGb: 13.1,
      repo: "stabilityai/stable-diffusion-xl-base-1.0",
    });

    expect(result.effectiveDevice).toBe("cpu");
    expect(result.riskLevel).not.toBe("safe");
    expect(result.reason).toMatch(/CPU generation/);
  });

  it("matches Qwen-Image's backend CPU route on Apple Silicon", () => {
    const result = assessImageGenerationSafety({
      width: 1024,
      height: 1024,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 57.7,
      runtimeFootprintMpsGb: 60,
      runtimeFootprintCpuGb: 72,
      repo: "Qwen/Qwen-Image",
    });

    expect(result.effectiveDevice).toBe("cpu");
    expect(result.modelFootprintGb).toBe(72);
    expect(result.reason).toMatch(/CPU generation/);
  });

  it("falls back safely for invalid dimensions", () => {
    const result = assessImageGenerationSafety({
      width: 0,
      height: 1024,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 23.7,
      repo: "black-forest-labs/FLUX.1-schnell",
    });

    expect(result.riskLevel).toBe("safe");
    expect(result.estimatedPeakGb).toBe(0);
  });
});

describe("imageDiscoverMemoryEstimate()", () => {
  beforeEach(() => {
    pinHostPlatformToMac();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  const baseVariant: ImageModelVariant = {
    id: "black-forest-labs/FLUX.1-schnell",
    familyId: "flux-fast",
    name: "FLUX.1 Schnell",
    provider: "Black Forest Labs",
    repo: "black-forest-labs/FLUX.1-schnell",
    link: "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
    runtime: "Diffusers",
    styleTags: ["general"],
    taskSupport: ["txt2img"],
    sizeGb: 23.7,
    recommendedResolution: "1024x1024",
    note: "Fast local generation.",
    availableLocally: false,
    estimatedGenerationSeconds: null,
  };

  it("returns a GB label at the recommended resolution", () => {
    const result = imageDiscoverMemoryEstimate(baseVariant);

    expect(result).not.toBeNull();
    expect(result!.label).toMatch(/^~\d+ GB @ 1024×1024$/);
    expect(result!.estimatedPeakGb).toBeGreaterThan(0);
  });

  it("uses the catalogue's size, and the Hub's sum of every weights file only without one (M3)", () => {
    const estimate = (sizeGb: number) => imageDiscoverMemoryEstimate({ ...baseVariant, coreWeightsGb: 10, sizeGb });

    expect(estimate(23.7)!.modelFootprintGb).toBeCloseTo(23.7 * 0.75, 2);
    expect(estimate(0)!.modelFootprintGb).toBeCloseTo(7.5, 2);
  });

  it("accounts for the text encoders and VAE a FLUX GGUF loads with", () => {
    const result = imageDiscoverMemoryEstimate({
      ...baseVariant,
      id: "black-forest-labs/FLUX.1-dev-gguf-q4km",
      name: "FLUX.1 Dev · GGUF Q4_K_M",
      repo: "black-forest-labs/FLUX.1-dev",
      ggufRepo: "city96/FLUX.1-dev-gguf",
      ggufFile: "flux1-dev-Q4_K_M.gguf",
      sizeGb: 6.8,
      coreWeightsGb: null,
      onDiskGb: 53.9,
    });

    expect(result).not.toBeNull();
    // M3: 6.8 GB of transformer, 9.9 GB of text encoders and VAE, 4.5 GB to work in; not one computer's 43 GB.
    expect(result!.modelFootprintGb).toBeCloseTo(21.2, 1);
  });

  it("prefers host-specific runtime footprint metadata when present", () => {
    const result = imageDiscoverMemoryEstimate({
      ...baseVariant,
      id: "Tongyi-MAI/Z-Image-Turbo",
      name: "Z-Image-Turbo",
      repo: "Tongyi-MAI/Z-Image-Turbo",
      sizeGb: 30.58,
      runtimeFootprintGb: 16,
      runtimeFootprintMpsGb: 20,
    });

    expect(result).not.toBeNull();
    expect(result!.modelFootprintGb).toBe(20);
    expect(result!.label).toMatch(/^~22 GB @ 1024×1024$/);
  });

  it("returns null when model size is unknown", () => {
    const result = imageDiscoverMemoryEstimate({
      ...baseVariant,
      sizeGb: 0,
      coreWeightsGb: null,
      repoSizeGb: null,
    });

    expect(result).toBeNull();
  });
});

describe("assessImageGenerationSafety() for mflux and sd.cpp", () => {
  it("keeps Qwen-Image-2.1 on mflux on the GPU and sizes it from the measured peak", () => {
    // Measured: 28.7-29.9 GB peak at 1024² on a 64 GB M4 Max. The diffusers
    // rules used to treat every "qwen-image" repo as CPU and reported danger.
    const result = assessImageGenerationSafety({
      width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64,
      baseModelFootprintGb: 33.1, runtimeFootprintMpsGb: 30.0,
      repo: "Qwen/Qwen-Image-2.1", engine: "mflux",
    });
    expect(result.effectiveDevice).toBe("mps");
    expect(result.estimatedPeakGb).toBeCloseTo(30, 1);
    expect(result.riskLevel).not.toBe("danger");
  });

  it("does not add the diffusers FLUX text-encoder allowance to an sd.cpp GGUF", () => {
    const result = assessImageGenerationSafety({
      width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64,
      baseModelFootprintGb: 6.9, runtimeFootprintGb: 14.0,
      repo: "leejet/FLUX.1-schnell-gguf", ggufFile: "flux1-schnell-q4_k.gguf", engine: "sdcpp",
    });
    expect(result.estimatedPeakGb).toBeCloseTo(14, 1);
    expect(result.riskLevel).toBe("safe");
  });

  it("still applies the diffusers rules when no engine is given", () => {
    const result = assessImageGenerationSafety({
      width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64,
      baseModelFootprintGb: 6.9, repo: "city96/FLUX.1-schnell-gguf", ggufFile: "flux1-schnell-Q4_K_S.gguf",
    });
    expect(result.modelFootprintGb).toBeCloseTo(6.9 + 14.4, 1);
  });

  it("grows the fused-attention estimate with pixel count", () => {
    const at = (size: number) => assessImageGenerationSafety({
      width: size, height: size, device: "mps", deviceMemoryGb: 64,
      baseModelFootprintGb: 16, repo: "black-forest-labs/FLUX.2-klein-4B", engine: "mflux",
    }).estimatedPeakGb;
    expect(at(1024)).toBeCloseTo(16, 1);
    expect(at(2048)).toBeGreaterThan(at(1024));
  });
});

describe("assessImageGenerationSafety() on a Vulkan build of stable-diffusion.cpp (D0297)", () => {
  const row = { width: 1024, height: 1024, engine: "sdcpp", deviceMemoryGb: 32, runtimeFootprintGb: 14.5, runtimeFootprintCpuGb: 40 };

  it("is a graphics card, not the processor and not a guess, with the computer's memory as its careful budget", () => {
    const safe = assessImageGenerationSafety({ ...row, device: "vulkan" });
    expect(safe).toMatchObject({ effectiveDevice: "vulkan", effectiveDeviceWasInferred: false });
    const tight = assessImageGenerationSafety({ ...row, device: "vulkan", deviceMemoryGb: 16 });
    expect(tight.riskLevel).not.toBe("safe");
    expect(tight.reason).toContain("this GPU");
  });

  it("says when the card's own memory is not known: an AMD or Intel card, not an NVIDIA one on Linux", () => {
    expect(assessImageGenerationSafety({ ...row, device: "vulkan", deviceMemoryGb: null }).cardMemoryUnknown).toBe(true);
    expect(assessImageGenerationSafety({ ...row, device: "vulkan", deviceMemoryGb: 24 }).cardMemoryUnknown).toBe(false);
    expect(assessImageGenerationSafety({ ...row, device: "cpu", deviceMemoryGb: null }).cardMemoryUnknown).toBe(false);
    // Without an NVIDIA card the backend's total is the computer's own memory (IMG-11), never the graphics card's.
    const fit = { status: "tight" as const, needGb: 14.5, usableGb: 24, headroomPct: 39, reason: "", basis: "estimated" as const, onProcessor: true };
    expect(assessImageGenerationSafety({ ...row, device: "vulkan", deviceMemoryGb: 32, fit }).cardMemoryUnknown).toBe(true);
    expect(assessImageGenerationSafety({ ...row, device: "cpu", deviceMemoryGb: 32, fit })).toMatchObject({ cardMemoryUnknown: false, deviceMemoryGb: 32 });
  });
});

describe("assessImageGenerationSafety() with a chat model loaded", () => {
  const base = {
    width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64,
    baseModelFootprintGb: 33.1, runtimeFootprintMpsGb: 30.0,
    repo: "Qwen/Qwen-Image-2.1", engine: "mflux",
  } as const;

  it("counts the memory a loaded chat model already holds", () => {
    const alone = assessImageGenerationSafety(base);
    const withChat = assessImageGenerationSafety({ ...base, otherResidentGb: 33 });
    expect(alone.riskLevel).not.toBe("danger");
    expect(withChat.riskLevel).toBe("danger");
    expect(withChat.reason).toContain("chat model holds about 33 GB");
  });

  it("ignores an empty chat slot", () => {
    expect(assessImageGenerationSafety({ ...base, otherResidentGb: 0 })).toEqual(assessImageGenerationSafety(base));
  });
});

describe("assessImageGenerationSafety() on CUDA", () => {
  // Measured on an RTX 4090 through the app (FLUX.2 Klein 4B, model offload, 4 steps): 9.1 / 10.0 / 15.6 GB at
  // 1024 / 1536 / 2048 px. The quadratic attention term said 9.2 / 17.3 / 39.2 GB and "danger" at 2048.
  const klein = { device: "cuda", deviceMemoryGb: 24, baseModelFootprintGb: 16, repo: "black-forest-labs/FLUX.2-klein-4B" };

  it("follows the measured FLUX.2 Klein peaks", () => {
    for (const [size, measured] of [[1024, 9.1], [1536, 10.0], [2048, 15.6]] as const) {
      const result = assessImageGenerationSafety({ ...klein, width: size, height: size });
      expect(Math.abs(result.estimatedPeakGb / measured - 1)).toBeLessThan(0.15);
      expect(result.riskLevel).toBe("safe");
    }
  });

  it("still warns when a size is too big for the card", () => {
    const result = assessImageGenerationSafety({ ...klein, width: 4096, height: 4096, deviceMemoryGb: 12 });
    expect(result.riskLevel).toBe("danger");
  });

  it("leaves Apple Silicon unchanged", () => {
    const mps = assessImageGenerationSafety({ ...klein, device: "mps", deviceMemoryGb: 64, width: 2048, height: 2048 });
    expect(mps.estimatedPeakGb).toBeCloseTo(16 * 0.75 + (256 * 256) ** 2 * 2 * 4 / 1024 ** 3, 3);
  });
});

describe("the Gallery's Runtime filter (IMG-15)", () => {
  it("counts every engine but the stand-in as real", () => {
    for (const label of ["Diffusers (cuda)", "stable-diffusion.cpp", "mflux", "", null]) expect(imageRuntimeKind(label), String(label)).toBe("real");
    expect(imageRuntimeKind("Placeholder engine")).toBe("placeholder");
  });

  it("takes an engine's line about itself for no note, and what comes with it for one", () => {
    const sdcpp = "Generated via sd.cpp subprocess (flux1-schnell-Q4_K.gguf).";
    for (const line of [null, "", sdcpp, "MLX native (flux2-klein, mflux 0.9.1)", "MLX native (z-image, mflux ?), peak 12.4 GB, model kept loaded"]) {
      expect(hasImageNote(line), String(line)).toBe(false);
    }
    for (const note of [`Only 1 of 4 pictures were made: The disk is full. · ${sdcpp}`, "MLX native (z-image, mflux 1); the warm worker failed (x), so this image ran as a one-off process", "Sampler not supported"]) {
      expect(hasImageNote(note), note).toBe(true);
    }
  });
});
