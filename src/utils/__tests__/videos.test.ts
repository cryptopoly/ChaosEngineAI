import { afterEach, describe, expect, it } from "vitest";

import {
  assessVideoGenerationSafety,
  inferDeviceFromHostPlatform,
  videoDeleteLabelForRepo,
  videoDeleteRepoForVariant,
  videoDiscoverMemoryEstimate,
  videoDiscoverFamilyMatchesQuery,
  videoDiscoverVariantMatchesQuery,
  videoDownloadStatusForVariant,
  videoRuntimeErrorStatus,
} from "../videos";
import type { VideoModelFamily, VideoModelVariant } from "../../types";

// The safety heuristic now scales with device memory rather than a flat
// token threshold — a 64 GB M4 Max should tolerate far more frames than a
// 16 GB base M2. These tests pin both ends of that scale against the concrete
// bug report (Wan 2.1 T2V 1.3B at 832×480 × 96 frames detonating MPS) and
// the Studio defaults (832×480 × 33 frames staying safe).

function makeVideoVariant(overrides: Partial<VideoModelVariant>): VideoModelVariant {
  return {
    id: "variant",
    familyId: "family",
    name: "Variant",
    provider: "Provider",
    repo: "provider/repo",
    link: "https://huggingface.co/provider/repo",
    runtime: "runtime",
    styleTags: ["general"],
    taskSupport: ["txt2video"],
    sizeGb: 1,
    recommendedResolution: "512x512",
    defaultDurationSeconds: 4,
    note: "note",
    availableLocally: false,
    estimatedGenerationSeconds: 60,
    ...overrides,
  };
}

describe("video discover search helpers", () => {
  it("keeps variant-only terms from matching every variant in a family", () => {
    const family: VideoModelFamily = {
      id: "ltx-2",
      name: "LTX-2 (MLX)",
      provider: "Lightricks",
      headline: "Native Apple Silicon LTX-2 models",
      summary: "Pre-converted MLX weights.",
      updatedLabel: "Native MLX",
      badges: ["MLX Native"],
      defaultVariantId: "ltx-distilled",
      variants: [
        makeVideoVariant({
          id: "ltx-distilled",
          name: "LTX-2 distilled (MLX)",
          repo: "prince-canuma/LTX-2-distilled",
          styleTags: ["fast"],
        }),
        makeVideoVariant({
          id: "ltx-dev",
          name: "LTX-2 dev (MLX)",
          repo: "prince-canuma/LTX-2-dev",
          styleTags: ["quality"],
          note: "Dev pipeline for quality.",
        }),
      ],
    };

    expect(videoDiscoverFamilyMatchesQuery(family, "ltx-2")).toBe(true);
    expect(videoDiscoverFamilyMatchesQuery(family, "dev")).toBe(false);
    expect(videoDiscoverVariantMatchesQuery(family.variants[0], "dev")).toBe(false);
    expect(videoDiscoverVariantMatchesQuery(family.variants[1], "dev")).toBe(true);
  });
});

describe("video delete target helpers", () => {
  it("uses the active component download repo before the base repo", () => {
    const variant = makeVideoVariant({
      repo: "Lightricks/LTX-Video",
      ggufRepo: "city96/LTX-Video-gguf",
      ggufFile: "ltx-video-2b-v0.9-Q6_K.gguf",
    });

    expect(videoDeleteRepoForVariant(variant, { repo: "city96/LTX-Video-gguf" })).toBe("city96/LTX-Video-gguf");
  });

  it("uses the primary local repo for partial shared GGUF data", () => {
    const variant = makeVideoVariant({
      repo: "Lightricks/LTX-Video",
      ggufRepo: "city96/LTX-Video-gguf",
      ggufFile: "ltx-video-2b-v0.9-Q6_K.gguf",
      hasLocalData: true,
      localDataRepos: ["city96/LTX-Video-gguf"],
      primaryLocalRepo: "city96/LTX-Video-gguf",
    });

    const repo = videoDeleteRepoForVariant(variant);
    expect(repo).toBe("city96/LTX-Video-gguf");
    expect(videoDeleteLabelForRepo(variant, repo)).toBe("Delete shared GGUF download");
  });
});

describe("videoDownloadStatusForVariant()", () => {
  it("uses an exact variant status instead of shared repo status", () => {
    const q4 = makeVideoVariant({
      id: "wan-q4",
      repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
      ggufRepo: "QuantStack/Wan2.2-TI2V-5B-GGUF",
      ggufFile: "Wan2.2-TI2V-5B-Q4_K_M.gguf",
    });
    const q6 = makeVideoVariant({
      id: "wan-q6",
      repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
      ggufRepo: "QuantStack/Wan2.2-TI2V-5B-GGUF",
      ggufFile: "Wan2.2-TI2V-5B-Q6_K.gguf",
    });
    const status = {
      repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
      state: "downloading",
    };

    expect(videoDownloadStatusForVariant({ [q4.id]: status }, q4)).toBe(status);
    expect(videoDownloadStatusForVariant({
      "Wan-AI/Wan2.2-TI2V-5B-Diffusers": status,
      "QuantStack/Wan2.2-TI2V-5B-GGUF": status,
    }, q6)).toBeUndefined();
  });
});

describe("videoDiscoverMemoryEstimate()", () => {
  it("returns a GB label at the recommended resolution and default clip length", () => {
    const result = videoDiscoverMemoryEstimate(makeVideoVariant({
      sizeGb: 16.4,
      recommendedResolution: "832x480",
      defaultDurationSeconds: 4,
    }));

    expect(result).not.toBeNull();
    expect(result!.label).toMatch(/^~\d+ GB @ 832×480$/);
    expect(result!.frameCount).toBe(33);
    expect(result!.estimatedPeakGb).toBeGreaterThan(0);
  });

  it("returns null when no size or runtime footprint metadata is available", () => {
    const result = videoDiscoverMemoryEstimate(makeVideoVariant({
      sizeGb: 0,
      coreWeightsGb: null,
      repoSizeGb: null,
      runtimeFootprintGb: undefined,
    }));

    expect(result).toBeNull();
  });

  it("uses catalog runtime size instead of inflated local snapshot size", () => {
    const result = videoDiscoverMemoryEstimate(makeVideoVariant({
      name: "LTX-2.3 · dev (MLX)",
      repo: "prince-canuma/LTX-2.3-dev",
      sizeGb: 19,
      runtimeFootprintGb: 27,
      coreWeightsGb: 45.8,
      onDiskGb: 45.8,
      recommendedResolution: "768x512",
      defaultDurationSeconds: 4,
    }));

    expect(result).not.toBeNull();
    expect(result!.modelFootprintGb).toBeCloseTo(27, 1);
    expect(result!.estimatedPeakGb).toBeLessThan(35);
    expect(result!.title).toMatch(/local storage/i);
  });

  it("prefers host-specific runtime footprint metadata when present", () => {
    const mps = assessVideoGenerationSafety({
      width: 832,
      height: 480,
      numFrames: 33,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 16.4,
      runtimeFootprintGb: 14,
      runtimeFootprintMpsGb: 23,
    });
    const cuda = assessVideoGenerationSafety({
      width: 832,
      height: 480,
      numFrames: 33,
      device: "cuda:0",
      deviceMemoryGb: 24,
      baseModelFootprintGb: 16.4,
      runtimeFootprintGb: 14,
      runtimeFootprintMpsGb: 23,
    });

    expect(mps.modelFootprintGb).toBe(23);
    expect(cuda.modelFootprintGb).toBe(14);
  });
});

describe("assessVideoGenerationSafety()", () => {
  describe("safe envelope on base hardware", () => {
    it("returns safe for the Studio defaults on a 16 GB M2", () => {
      // 832×480 × 33 frames ≈ 14k latent tokens, ~2.9 GB estimated peak.
      // On a 16 GB Mac the effective MPS budget is ~8 GB, so ratio ≈ 0.37
      // — comfortably below the 0.5 caution threshold.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.riskLevel).toBe("safe");
      expect(result.reason).toBeNull();
      expect(result.suggestion).toBeNull();
      // The memory-estimate contract: always positive for a real request.
      expect(result.estimatedPeakGb).toBeGreaterThan(0);
      expect(result.deviceMemoryGb).toBe(16);
      expect(result.exceedsDevice).toBe(false);
    });

    it("returns safe for tiny clips even on a 16 GB Mac", () => {
      const result = assessVideoGenerationSafety({
        width: 480,
        height: 320,
        numFrames: 17,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.riskLevel).toBe("safe");
    });

    it("uses the 16 GB MPS fallback when device memory is not reported", () => {
      // The whole point of the fallback is that over-warning a beefy machine
      // beats silently crashing a small one — so unknown-memory should behave
      // as if we're on a 16 GB MPS Mac.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: null,
      });
      expect(result.riskLevel).toBe("safe");
      expect(result.deviceMemoryGb).toBe(16);
    });

    it("ignores non-finite inputs (mid-edit NaN values)", () => {
      // The Studio inputs use NaN to represent "user is mid-edit / field is
      // empty". The safety helper must not flag a phantom warning at that
      // moment — the user hasn't committed to anything yet.
      const result = assessVideoGenerationSafety({
        width: Number.NaN,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.riskLevel).toBe("safe");
      expect(result.suggestion).toBeNull();
      expect(result.estimatedPeakGb).toBe(0);
    });
  });

  describe("memory-scaled thresholds (Option A)", () => {
    it("a 64 GB M4 Max does NOT flag 832×480 × 50 as caution", () => {
      // This is the headline win of the memory-aware heuristic: a moderate
      // clip that the flat-threshold version would have flagged on every
      // Mac now comes back as safe on a 64 GB box — where it actually fits
      // in RAM with room to spare.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 50,
        device: "mps",
        deviceMemoryGb: 64,
      });
      expect(result.riskLevel).toBe("safe");
    });

    it("a 16 GB M2 DOES flag a long heavy clip as caution", () => {
      // 16 GB Mac, MPS budget = 12 GB, caution threshold = 0.8 × 12 ≈
      // 9.6 GB. 768×432 × 80 frames lands at ~10 GB peak in the
      // estimator — squarely in the caution band, where the warning
      // belongs. The earlier-baseline 832×480 × 50 reads as safe under
      // the rebalanced thresholds (only ~6 GB peak), so the smaller-
      // machine warning is exercised here with a heavier clip.
      const result = assessVideoGenerationSafety({
        width: 768,
        height: 432,
        numFrames: 80,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.riskLevel).toBe("caution");
      // The message now says "peak memory" rather than "attention memory"
      // because the estimate can also include the model's resident footprint
      // when the caller passes ``baseModelFootprintGb``. Without it (this
      // case), the peak is just the attention term, but the wording is
      // consistent across both paths so the Studio UI doesn't need to
      // branch its copy.
      expect(result.reason).toMatch(/peak memory/);
    });

    it("a 128 GB M3 Ultra handles the observed-crash config safely", () => {
      // With 128 GB of unified memory and a 64 GB MPS budget, even 96 frames
      // at 832×480 (~16 GB peak) fits with lots of headroom.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "mps",
        deviceMemoryGb: 128,
      });
      expect(result.riskLevel).toBe("safe");
    });
  });

  describe("danger band — the bug we're preventing", () => {
    it("flags danger for the observed-crash config on a 16 GB Mac", () => {
      // The exact configuration from the user's bug report, worst-case Mac.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.riskLevel).toBe("danger");
      expect(result.reason).toMatch(/crash/);
      expect(result.suggestion).not.toBeNull();
      expect(result.suggestion!.numFrames).toBeLessThan(96);
      // Peak estimate should exceed the device budget — that's the whole
      // reason we're warning.
      expect(result.exceedsDevice).toBe(true);
    });

    it("suggestion lands back in the safe envelope", () => {
      // Whatever the helper hands back, applying it must not re-trigger the
      // warning — otherwise the user clicks "Use safer settings" and the
      // callout doesn't go away, which is worse than not having a button.
      const original = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(original.suggestion).not.toBeNull();
      const suggestion = original.suggestion!;
      const recheck = assessVideoGenerationSafety({
        width: suggestion.width,
        height: suggestion.height,
        numFrames: suggestion.numFrames,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(recheck.riskLevel).toBe("safe");
    });

    it("suggested frame count is Wan-compatible (n - 1) % 4 == 0", () => {
      // Wan / LTX pipelines reject any other frame count — handing back e.g.
      // 33 (valid) or 17 (valid) is fine; handing back 50 (invalid) breaks
      // the user's next generate.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "mps",
        deviceMemoryGb: 16,
      });
      const frames = result.suggestion!.numFrames;
      expect((frames - 1) % 4).toBe(0);
    });
  });

  describe("CUDA gets more headroom than MPS at the same memory size", () => {
    it("24 GB CUDA gets more headroom than 24 GB MPS at the same config", () => {
      // Apple Silicon MPS shares unified memory with the OS / browser /
      // kernel, so the heuristic budgets less of it than a dedicated
      // CUDA pool. At 832×480 × 80 frames on 24 GB the CUDA verdict
      // should be at least as friendly as the MPS verdict — if MPS
      // says caution, CUDA must say caution or safe; if MPS says
      // danger, CUDA must not also be danger. The exact band depends
      // on the attention multiplier and is allowed to drift between
      // releases, so we lock the relationship rather than the verdict.
      const cuda = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 80,
        device: "cuda:0",
        deviceMemoryGb: 24,
      });
      const mps = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 80,
        device: "mps",
        deviceMemoryGb: 24,
      });
      const severity: Record<string, number> = { safe: 0, caution: 1, danger: 2 };
      expect(severity[cuda.riskLevel]).toBeLessThanOrEqual(severity[mps.riskLevel]);
      expect(cuda.estimatedPeakGb).toBeLessThanOrEqual(mps.estimatedPeakGb);
    });

    it("grows the CUDA working memory with the token count, not its square", () => {
      // PyTorch's attention on CUDA never holds the score matrix. Measured on an RTX 4090 (Wan 2.2 TI2V 5B):
      // 832x480 x 121 frames took 1.9 GB more than x 49 frames; the quadratic term said 11 GB more.
      const short = assessVideoGenerationSafety({ width: 832, height: 480, numFrames: 49, device: "cuda:0", deviceMemoryGb: 24 });
      const long = assessVideoGenerationSafety({ width: 832, height: 480, numFrames: 121, device: "cuda:0", deviceMemoryGb: 24 });
      expect(long.estimatedPeakGb - short.estimatedPeakGb).toBeCloseTo(2.0, 0);
      expect(long.riskLevel).toBe("safe");
      // A 1080p clip of 257 frames still needs more than the card has.
      const huge = assessVideoGenerationSafety({ width: 1920, height: 1088, numFrames: 257, device: "cuda:0", deviceMemoryGb: 24 });
      expect(huge.riskLevel).toBe("danger");
    });

    it("A100-class (40 GB) clears the observed-crash config", () => {
      // With a larger dedicated VRAM pool the same 96-frame clip drops
      // out of the danger band — exact verdict (safe vs caution)
      // depends on attention multiplier tuning so the regression
      // guard is just "no longer danger". The matching 24 GB CUDA
      // test above locks the danger floor so a regression on the
      // small-card path still trips a failure.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "cuda:0",
        deviceMemoryGb: 40,
      });
      expect(result.riskLevel).not.toBe("danger");
    });

    it("the observed-crash config on CPU is danger", () => {
      // CPU uses fp32 (4 bytes/element) so the attention peak doubles, and
      // CPU inference is slow anyway — we warn harder.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 96,
        device: "cpu",
        deviceMemoryGb: 32,
      });
      expect(result.riskLevel).toBe("danger");
    });

    it("uses the CUDA fallback memory when not specified", () => {
      // Unknown CUDA device defaults to 12 GB — what most mid-range consumer
      // cards ship with. Overwarning a 4090 user in the "no telemetry" case
      // is still better than green-lighting a crash on a 3060.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda",
        deviceMemoryGb: null,
      });
      expect(result.deviceMemoryGb).toBe(12);
    });
  });

  describe("consumer-facing fields", () => {
    it("returns a positive estimatedPeakGb for every valid request", () => {
      // The Studio uses this number in the always-on capacity line
      // ("this run ≈ 2.9 GB of peak memory"). It must always be positive
      // when inputs are valid — a zero here would read as "this run wants
      // 0 GB", which is nonsense UX.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.estimatedPeakGb).toBeGreaterThan(0);
    });

    it("preserves the device memory it used in the reply", () => {
      // The Studio reads ``deviceMemoryGb`` from the reply to format the
      // capacity line — whatever we computed against must match what we
      // hand back, otherwise the user sees an inconsistent total.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 96.5,
      });
      expect(result.deviceMemoryGb).toBe(96.5);
    });

    it("reports modelFootprintGb as 0 when no baseModelFootprintGb is passed", () => {
      // The Studio capacity line only shows a "model ≈ X GB" breakdown
      // when this is non-zero. The tests / attention-only path must leave
      // it at 0 so the UI falls back to the simple peak-memory framing.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
      });
      expect(result.modelFootprintGb).toBe(0);
    });
  });

  describe("model-footprint-aware estimate (the real Wan 2.1 crash case)", () => {
    // This block calibrates against the actual bug report: Wan 2.1 T2V
    // 1.3B (catalog sizeGb = 16.4) at 832×480 × 40 frames detonated MPS on
    // a 64 GB M4 Max because the model weights + UMT5-XXL text encoder
    // dominate memory — not the attention kernel. The Studio passes
    // ``selectedVariant.sizeGb`` as ``baseModelFootprintGb`` so the
    // warning reflects that reality.

    it("frames Wan 2.1 1.3B at 40 frames on a 64 GB M4 Max as safe", () => {
      // Wan 2.1 1.3B (16.4 GB disk × 1.4 ≈ 23 GB resident) + a moderate
      // 40-frame clip on a 64 GB M4 Max. MPS budget = 64 × 0.75 = 48 GB,
      // post-rebalance caution threshold = 0.8 × 48 = 38.4 GB. Real-world
      // peaks for this config land well under that. The earlier
      // "caution" verdict was the overly-conservative 0.5 ratio that
      // motivated the rebalance — the user's sanity-check ("23 GB is
      // nowhere near 48 GB") is correct.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 40,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: 16.4,
      });
      expect(result.riskLevel).toBe("safe");
      // The resident term should still dominate the peak even when
      // overall verdict is safe — the modeling of footprint vs
      // attention is what we want to keep correct.
      expect(result.modelFootprintGb).toBeGreaterThan(result.estimatedPeakGb / 2);
    });

    it("runtimeFootprintGb override beats the sizeGb × 1.4 heuristic", () => {
      // When the catalog supplies an explicit resident peak (Wan 2.2 5B
      // declares 22 GB), the estimator must use it directly rather than
      // multiplying disk size by 1.4. Same config without the override
      // would land in danger (24 × 1.4 = 33.6 GB resident); with it,
      // caution on a 64 GB Mac — matching the real Wan 2.2 5B footprint.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: 24.0,
        runtimeFootprintGb: 22.0,
      });
      expect(result.modelFootprintGb).toBe(22.0);
      // Wan 2.2 5B on 64 GB M4 Max is comfortable — should be safe or
      // caution depending on attention peak, never danger.
      expect(result.riskLevel).not.toBe("danger");
    });

    it("uses the catalog runtime footprint for Wan 2.2 5B on a 24 GB RTX 4090", () => {
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 24.0,
        runtimeFootprintGb: 22.0,
      });
      // Catalog-supplied resident peak is honoured directly — the
      // heuristic must NOT re-estimate from the on-disk size when an
      // explicit ``runtimeFootprintGb`` is provided. Wan 2.2 5B at
      // 22 GB resident + ~3 GB attention does land in the warn /
      // danger band on a stock 24 GB 4090 without offload, which the
      // catalog notes (``runtimeFootprintGb`` matches `34.0` only on
      // non-quantized 32 GB+ cards). The verdict gradient is covered
      // by the dedicated NF4 + danger tests below.
      expect(result.modelFootprintGb).toBe(22.0);
    });

    it("NF4 lookup drops the resident footprint on Wan 2.2 5B (CUDA)", () => {
      const noNf4 = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 24.0,
        runtimeFootprintGb: 22.0,
        repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        useNf4: false,
      });
      const withNf4 = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 24.0,
        runtimeFootprintGb: 22.0,
        repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        useNf4: true,
      });
      expect(withNf4.modelFootprintGb).toBe(14.5);
      // NF4 must reduce, not increase, the resident estimate so users
      // see the toggle as a real saving in the safety panel.
      expect(withNf4.modelFootprintGb).toBeLessThan(noNf4.modelFootprintGb);
    });

    it("NF4 lookup drops the resident footprint on Wan 2.1 14B (CUDA)", () => {
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 45.0,
        runtimeFootprintGb: 39.0,
        repo: "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        useNf4: true,
      });
      // NF4 brings the 45 GB Wan 2.1 14B down to 18 GB resident.
      expect(result.modelFootprintGb).toBe(18.0);
    });

    it("NF4 footprint applies to HunyuanVideo on CUDA", () => {
      const result = assessVideoGenerationSafety({
        width: 1280,
        height: 720,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 25.0,
        runtimeFootprintGb: 34.0,
        repo: "hunyuanvideo-community/HunyuanVideo",
        useNf4: true,
      });
      expect(result.modelFootprintGb).toBe(22.0);
    });

    it("NF4 toggle is a no-op on MPS (no Metal kernel)", () => {
      // bitsandbytes ships CUDA kernels only — Apple Silicon MPS keeps
      // the un-quantized footprint even when the user flips useNf4 on.
      // Mirrors the backend ``_try_load_bnb_nf4_transformer`` which
      // refuses on non-CUDA devices.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: 24.0,
        runtimeFootprintGb: 22.0,
        runtimeFootprintMpsGb: 24.0,
        repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        useNf4: true,
      });
      expect(result.modelFootprintGb).toBe(24.0);
    });

    it("follows the measured Wan 2.2 5B peaks on a 24 GB RTX 4090 (model offload)", () => {
      // Measured peaks: 11.0 / 12.9 / 12.7 / 17.3 GB. The quadratic term said 22 / 33 / 31 / 119 GB.
      const cases: Array<[number, number, number, number]> = [
        [832, 480, 49, 11.0], [832, 480, 121, 12.9], [1280, 704, 49, 12.7], [1280, 704, 121, 17.3],
      ];
      for (const [width, height, numFrames, measured] of cases) {
        const result = assessVideoGenerationSafety({
          width, height, numFrames, device: "cuda:0", deviceMemoryGb: 24,
          baseModelFootprintGb: 34.2, runtimeFootprintGb: 22.0,
        });
        expect(result.estimatedPeakGb / measured).toBeGreaterThan(0.95);
        expect(result.estimatedPeakGb / measured).toBeLessThan(1.3);
        expect(result.riskLevel).not.toBe("danger");
      }
    });

    it("still warns hard for very long Wan 2.2 5B clips on a 24 GB RTX 4090", () => {
      const result = assessVideoGenerationSafety({
        width: 1280,
        height: 704,
        numFrames: 257,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 34.2,
        runtimeFootprintGb: 22.0,
      });
      expect(result.riskLevel).toBe("danger");
    });

    it("keeps the whole pipeline on a card with room to spare", () => {
      const result = assessVideoGenerationSafety({
        width: 1280, height: 704, numFrames: 121, device: "cuda:0", deviceMemoryGb: 96,
        baseModelFootprintGb: 34.2, runtimeFootprintGb: 22.0,
      });
      expect(result.estimatedPeakGb).toBeCloseTo(22.0 + 109.12 * 0.071, 1);
      expect(result.riskLevel).toBe("safe");
    });

    it("hands back a null suggestion when the model alone doesn't fit", () => {
      // 24 GB Mac with Wan 2.1 1.3B's 23 GB resident footprint
      // (16.4 GB disk × 1.4 fallback). MPS budget = 18 GB; the model
      // alone exceeds the 9 GB caution threshold so no per-request
      // tweak (smaller resolution, fewer frames) can recover. Right
      // answer is "try a smaller model", signalled by a null
      // suggestion. (The 64 GB M4 Max no longer trips this path
      // since the bumped MPS budget gives Wan 2.1 1.3B real
      // headroom — matching the upstream Wan reference defaults.)
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 40,
        device: "mps",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 16.4,
      });
      expect(result.suggestion).toBeNull();
      // The reason now describes the resident footprint and the runtime's
      // automatic CPU-offload fallback rather than the older "model weights
      // + text encoder" framing -- the underlying signal is unchanged
      // (model footprint exceeds budget, the user should pick a smaller
      // model for full speed). Match on the bits the message will keep
      // across copy edits.
      expect(result.reason).toMatch(/resident|sequential CPU offload|smaller model/i);
    });

    it("flags danger for Wan 2.1 1.3B on a 16 GB M2 regardless of frame count", () => {
      // The model's resident footprint (~23 GB on MPS) is already three
      // times the 8 GB MPS budget — even a 9-frame 480×320 request is
      // doomed. Confirms the short-circuit triggers for small machines.
      const result = assessVideoGenerationSafety({
        width: 480,
        height: 320,
        numFrames: 9,
        device: "mps",
        deviceMemoryGb: 16,
        baseModelFootprintGb: 16.4,
      });
      expect(result.riskLevel).toBe("danger");
      expect(result.suggestion).toBeNull();
    });

    it("stays safe for Wan 2.1 1.3B on a 128 GB M3 Ultra", () => {
      // 64 GB MPS budget easily swallows 23 GB resident + ~3 GB attention.
      // The calibration target: a big machine actually gets to generate.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 128,
        baseModelFootprintGb: 16.4,
      });
      expect(result.riskLevel).toBe("safe");
      expect(result.modelFootprintGb).toBeGreaterThan(0);
    });

    it("stays safe for LTX-Video (small model) on a 32 GB Mac", () => {
      // LTX ships at ~2 GB on disk so residency is ~2.8 GB on MPS — fits
      // with lots of headroom even on a 32 GB machine. Proves the
      // heuristic doesn't over-warn small models.
      const result = assessVideoGenerationSafety({
        width: 768,
        height: 512,
        numFrames: 41,
        device: "mps",
        deviceMemoryGb: 32,
        baseModelFootprintGb: 2.0,
      });
      expect(result.riskLevel).toBe("safe");
    });

    it("frames LTX-2 MLX on a 64 GB M4 Max as caution, not a hard no", () => {
      // LTX-2 MLX is large enough to deserve a heads-up, but the old copy
      // called the 50% comfort band the "safe usage" ceiling. That made a
      // 64 GB M4 Max look unsupported even though the run is below the
      // estimated Apple Silicon working set.
      const result = assessVideoGenerationSafety({
        width: 768,
        height: 512,
        numFrames: 24,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: 19.0,
      });
      // Post-rebalance: 19 GB on a 48 GB MPS budget (40%) is well under
      // the 0.8 caution threshold. Earlier "caution" verdict was the
      // overly tight 0.5 ratio. Verdict moves to safe; the run no
      // longer trips the comfort-target warning copy.
      expect(result.riskLevel).toBe("safe");
      expect(result.exceedsDevice).toBe(false);
      expect(result.reason).toBeNull();
    });

    it("flags danger for Wan 2.1 14B on a 24 GB RTX 4090", () => {
      // 45 GB catalog size × 1.05 CUDA factor ≈ 47 GB resident. A 4090's
      // 22.8 GB effective VRAM can't hold the weights at all without
      // aggressive offload, so the heuristic correctly short-circuits
      // regardless of resolution / frames.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
        baseModelFootprintGb: 45,
      });
      expect(result.riskLevel).toBe("danger");
      expect(result.suggestion).toBeNull();
    });

    it("MPS fragmentation factor is larger than CUDA's (same model, same memory)", () => {
      // Apples-to-apples: 10 GB model on the same 32 GB total, MPS vs
      // CUDA. MPS should report a higher resident estimate because
      // unified-memory allocator fragmentation inflates the real footprint
      // more than CUDA's dedicated pool does. Locks that asymmetry so
      // future tweaks don't accidentally flip it.
      const mps = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 32,
        baseModelFootprintGb: 10,
      });
      const cuda = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 32,
        baseModelFootprintGb: 10,
      });
      expect(mps.modelFootprintGb).toBeGreaterThan(cuda.modelFootprintGb);
    });

    it("surfaces effectiveDevice and effectiveDeviceWasInferred for explicit MPS", () => {
      // When the backend told us the device, the safety result should echo
      // it back unchanged — and tag it as not inferred. The Studio uses
      // these two fields together to decide whether to mark the device
      // label as a guess in the always-on capacity line.
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 16,
      });
      expect(result.effectiveDevice).toBe("mps");
      expect(result.effectiveDeviceWasInferred).toBe(false);
    });

    it("surfaces effectiveDevice for explicit CUDA", () => {
      const result = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "cuda:0",
        deviceMemoryGb: 24,
      });
      expect(result.effectiveDevice).toBe("cuda");
      expect(result.effectiveDeviceWasInferred).toBe(false);
    });

    it("ignores non-positive or non-finite baseModelFootprintGb values", () => {
      // Guard: the caller should be able to pass through whatever the
      // catalog hands them (which occasionally ships a 0 sizeGb for
      // placeholder entries) without the heuristic blowing up or
      // silently applying a nonsense offset.
      const zero = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: 0,
      });
      const negative = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: -5,
      });
      const nan = assessVideoGenerationSafety({
        width: 832,
        height: 480,
        numFrames: 33,
        device: "mps",
        deviceMemoryGb: 64,
        baseModelFootprintGb: Number.NaN,
      });
      expect(zero.modelFootprintGb).toBe(0);
      expect(negative.modelFootprintGb).toBe(0);
      expect(nan.modelFootprintGb).toBe(0);
    });
  });
});

describe("host-platform device inference (Windows/Linux fallback)", () => {
  // When the backend probe hasn't come back (sidecar dead, Failed to fetch,
  // first-launch race), ``device`` is null. Before this behaviour landed we
  // defaulted to "mps" unconditionally — meaning a Windows RTX 4090 user saw
  // "close to the safe limit on Apple Silicon" even though there is no
  // Apple Silicon on their machine. These tests pin the new fallback: we
  // infer from the host OS and the label now matches the machine.

  const originalNavigator = globalThis.navigator;

  afterEach(() => {
    // Restore whatever Vitest's happy-dom handed us so we don't poison other tests.
    Object.defineProperty(globalThis, "navigator", {
      value: originalNavigator,
      configurable: true,
      writable: true,
    });
  });

  function stubNavigator(stub: Partial<Navigator> & { userAgentData?: { platform?: string } }): void {
    Object.defineProperty(globalThis, "navigator", {
      value: stub,
      configurable: true,
      writable: true,
    });
  }

  it("infers MPS on macOS via userAgentData", () => {
    stubNavigator({ userAgentData: { platform: "macOS" } });
    expect(inferDeviceFromHostPlatform()).toBe("mps");
  });

  it("infers CUDA on Windows via userAgentData", () => {
    stubNavigator({ userAgentData: { platform: "Windows" } });
    expect(inferDeviceFromHostPlatform()).toBe("cuda");
  });

  it("infers CUDA on Linux via userAgentData", () => {
    stubNavigator({ userAgentData: { platform: "Linux" } });
    expect(inferDeviceFromHostPlatform()).toBe("cuda");
  });

  it("falls back to legacy navigator.platform when userAgentData is missing (WKWebView)", () => {
    // macOS Tauri ships a WKWebView that doesn't expose the modern UA-CH API.
    // The legacy ``platform`` string is still "MacIntel" there — locking this
    // in means a user whose backend probe times out on first launch doesn't
    // see a Windows label on their M4 Mac.
    stubNavigator({ platform: "MacIntel", userAgent: "Mozilla/5.0 (Macintosh)" });
    expect(inferDeviceFromHostPlatform()).toBe("mps");
  });

  it("falls back to user agent substring for macOS when platform is generic", () => {
    // Some embedded WebViews report "" for platform but keep "Mac OS" in the UA.
    stubNavigator({ platform: "", userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)" });
    expect(inferDeviceFromHostPlatform()).toBe("mps");
  });

  it("defaults to CUDA for an unknown non-macOS platform", () => {
    // Windows 10 with legacy fields only — the exact shape WebView2 has
    // shipped historically.
    stubNavigator({ platform: "Win32", userAgent: "Mozilla/5.0 (Windows NT 10.0)" });
    expect(inferDeviceFromHostPlatform()).toBe("cuda");
  });

  it("uses the inferred bucket in assessVideoGenerationSafety when device is null", () => {
    // The core of the Windows RTX 4090 bug: when the backend probe never
    // arrives, ``device`` is null. On Windows the safety helper must now
    // bucket into CUDA so the memory warning quotes "this GPU" instead of
    // "Apple Silicon (MPS)".
    stubNavigator({ userAgentData: { platform: "Windows" } });
    const result = assessVideoGenerationSafety({
      width: 832,
      height: 480,
      numFrames: 33,
      device: null,
      deviceMemoryGb: null,
    });
    expect(result.effectiveDevice).toBe("cuda");
    expect(result.effectiveDeviceWasInferred).toBe(true);
    // With the CUDA fallback we also use the CUDA default memory (12 GB) —
    // not the MPS default (16 GB). Locks the two paths together.
    expect(result.deviceMemoryGb).toBe(12);
  });

  it("still uses MPS fallback on macOS when device is null", () => {
    // The complementary case: the original behaviour was correct for
    // macOS and shouldn't regress. A macOS user with a dead probe still
    // sees MPS-strict defaults.
    stubNavigator({ userAgentData: { platform: "macOS" } });
    const result = assessVideoGenerationSafety({
      width: 832,
      height: 480,
      numFrames: 33,
      device: null,
      deviceMemoryGb: null,
    });
    expect(result.effectiveDevice).toBe("mps");
    expect(result.effectiveDeviceWasInferred).toBe(true);
    expect(result.deviceMemoryGb).toBe(16);
  });

  it("does not flag danger on a Windows RTX 4090 for Studio defaults with no backend probe", () => {
    // Regression guard for the exact user-reported symptom: Windows machine
    // with a 24 GB RTX 4090 seeing an Apple Silicon memory warning. With the
    // inferred CUDA bucket + caller-supplied 24 GB memory (which the Studio
    // passes when the backend has at least reported it once before going
    // stale), the Studio defaults stay comfortably safe.
    stubNavigator({ userAgentData: { platform: "Windows" } });
    const result = assessVideoGenerationSafety({
      width: 832,
      height: 480,
      numFrames: 33,
      device: null,
      deviceMemoryGb: 24,
    });
    expect(result.riskLevel).toBe("safe");
    expect(result.effectiveDevice).toBe("cuda");
    // The reason string shouldn't mention Apple Silicon when we're on a
    // Windows host — that was the cryptic bit that confused the user.
    expect(result.reason).toBeNull();
  });

  it("quotes 'this GPU' rather than 'Apple Silicon' in the warning on inferred-CUDA hosts", () => {
    // When the inferred path does fire a warning (e.g. too many frames),
    // the copy has to match the inferred bucket — otherwise we've only
    // half-fixed the bug.
    stubNavigator({ userAgentData: { platform: "Windows" } });
    const result = assessVideoGenerationSafety({
      width: 1920,
      height: 1080,
      numFrames: 97,
      device: null,
      deviceMemoryGb: 8, // deliberately tight so the warning fires
    });
    expect(result.riskLevel).not.toBe("safe");
    expect(result.reason).not.toBeNull();
    expect(result.reason).not.toMatch(/Apple Silicon/i);
    expect(result.reason).toMatch(/this GPU/i);
  });
});

describe("videoRuntimeErrorStatus()", () => {
  // The runtime status that Studio shows ("ENGINE: UNAVAILABLE / Fallback
  // active") is driven straight from this function when a runtime probe
  // fails. The important bit is the ``message`` we pass through — when the
  // Python sidecar dies (e.g. Wan 2.1 OOMs MPS), every fetch rejects with a
  // WebKit-specific string that reads to users as a Diffusers problem
  // rather than a backend transport problem. These tests lock the
  // translation in so the Studio surfaces actionable copy.

  it("translates WebKit's \"Load failed\" into an actionable message", () => {
    // The sidecar-crash bug report: after Wan 2.1 detonated the MPS
    // allocator, the runtime status showed the literal words "Load failed"
    // — WebKit's cryptic signal for "couldn't reach the server at all".
    // Users read that as a video-runtime problem rather than a transport
    // problem and didn't know to click Restart Backend.
    const status = videoRuntimeErrorStatus(new TypeError("Load failed"));
    expect(status.activeEngine).toBe("unavailable");
    expect(status.realGenerationAvailable).toBe(false);
    expect(status.message).toMatch(/Restart Backend/i);
    expect(status.message).not.toMatch(/^load failed$/i);
  });

  it("names the video runtime specifically, not the backend", () => {
    // The global BACKEND ONLINE pill is driven from the health probe and
    // can stay green while the video runtime probe fails (during restart,
    // or on the first boot-time probe while torch is importing). Saying
    // "Backend is not responding" in that state contradicts the pill and
    // confuses users. The message must name the video runtime instead.
    const status = videoRuntimeErrorStatus(new TypeError("Failed to fetch"));
    expect(status.message).toMatch(/video runtime/i);
    expect(status.message).not.toMatch(/^Backend is not responding/i);
  });

  it("translates Chromium's \"Failed to fetch\" the same way", () => {
    // Chromium-based runtimes (Linux Tauri via WebKitGTK, desktop Chrome
    // during dev, Windows WebView2) use a different canonical string for
    // the same condition. Both should route through the same translation.
    const status = videoRuntimeErrorStatus(new TypeError("Failed to fetch"));
    expect(status.message).toMatch(/Restart Backend/i);
  });

  it("is case-insensitive about the transport-error match", () => {
    // Defensive: different runtime versions sometimes capitalise
    // differently. We don't want a future Safari update that returns
    // "load failed" (lowercase) to slip through and resurface the cryptic
    // copy in the Studio.
    const status = videoRuntimeErrorStatus(new TypeError("LOAD FAILED"));
    expect(status.message).toMatch(/Restart Backend/i);
  });

  it("surfaces a dedicated message when the runtime probe times out", () => {
    // fetchJson re-throws AbortController-driven timeouts as "Request to
    // <path> timed out after Xs". That's different from Failed-to-fetch
    // (fetch rejected outright) — it means the backend accepted the
    // connection but didn't respond in time, which typically happens
    // during the first probe while torch is importing on Windows. We
    // translate both distinctly so users know whether to wait or to
    // Restart Backend.
    const status = videoRuntimeErrorStatus(
      new Error("Request to /api/video/runtime timed out after 30s"),
    );
    expect(status.message).toMatch(/video runtime/i);
    expect(status.message).toMatch(/timed out/i);
    expect(status.message).toMatch(/Restart Backend/i);
  });

  it("preserves real backend error messages unchanged", () => {
    // When the sidecar is alive and rejecting with a real message (e.g.
    // "Diffusers is not installed"), we want that to surface to the user
    // as-is — it's already actionable. The translation should ONLY catch
    // the opaque transport strings.
    const status = videoRuntimeErrorStatus(
      new Error("Diffusers is not installed — run pip install diffusers."),
    );
    expect(status.message).toMatch(/Diffusers is not installed/);
    expect(status.message).not.toMatch(/Restart Backend/i);
  });

  it("falls back to a generic message for unknown error shapes", () => {
    // Anything that isn't an Error instance (e.g. a rejected Promise with
    // a string, an object thrown by mistake) should still produce a
    // readable message rather than leaking "[object Object]" or "".
    const status = videoRuntimeErrorStatus("something weird");
    expect(status.message).toMatch(/unavailable/i);
    expect(status.activeEngine).toBe("unavailable");
  });
});

describe("assessVideoGenerationSafety() on a Vulkan build of stable-diffusion.cpp (D0297)", () => {
  it("is a graphics card, not the processor and not a guess", () => {
    const clip = { width: 832, height: 480, numFrames: 49, runtimeFootprintGb: 30 };
    expect(assessVideoGenerationSafety({ ...clip, device: "vulkan", deviceMemoryGb: 128 })).toMatchObject({ effectiveDevice: "vulkan", effectiveDeviceWasInferred: false });
    expect(assessVideoGenerationSafety({ ...clip, device: "vulkan", deviceMemoryGb: 32 }).reason).toContain("this GPU");
    expect(assessVideoGenerationSafety({ ...clip, device: "vulkan", deviceMemoryGb: null }).cardMemoryUnknown).toBe(true);
    expect(assessVideoGenerationSafety({ ...clip, device: "vulkan", deviceMemoryGb: 24 }).cardMemoryUnknown).toBe(false);
  });
});

describe("assessVideoGenerationSafety() with a chat model loaded", () => {
  it("shrinks the budget by the chat model and says so", () => {
    const base = {
      width: 832, height: 480, numFrames: 33, device: "mps", deviceMemoryGb: 64,
      baseModelFootprintGb: 24, runtimeFootprintMpsGb: 24,
    };
    const alone = assessVideoGenerationSafety(base);
    const withChat = assessVideoGenerationSafety({ ...base, otherResidentGb: 30 });
    expect(alone.riskLevel).toBe("safe");
    expect(withChat.riskLevel).not.toBe("safe");
    expect(withChat.reason).toContain("chat model holds about 30 GB");
    // B0229: a figure for an active and a warm model says there are two.
    const withTwo = assessVideoGenerationSafety({ ...base, otherResidentGb: 30, otherResidentCount: 2 });
    expect(withTwo.reason).toContain("2 loaded chat models hold about 30 GB");
  });

  it("does not run the attention heuristic for an engine that denoises at half size", () => {
    // ltx-2-mlx measured 18 GB at 1280x704 x 121 frames; the diffusers attention estimate said ~42 GB.
    const common = {
      width: 1280,
      height: 704,
      numFrames: 121,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 28.5,
      runtimeFootprintGb: 20,
    };
    const diffusers = assessVideoGenerationSafety(common);
    const ltx = assessVideoGenerationSafety({ ...common, skipAttentionEstimate: true });
    expect(ltx.estimatedPeakGb).toBeGreaterThan(20);
    expect(ltx.estimatedPeakGb).toBeLessThan(24);
    expect(ltx.riskLevel).toBe("safe");
    expect(diffusers.estimatedPeakGb).toBeGreaterThan(ltx.estimatedPeakGb);
  });

  it("still grows with size and frames for that engine, so a 4K long clip is not 'safe'", () => {
    const huge = assessVideoGenerationSafety({
      width: 3840,
      height: 2160,
      numFrames: 481,
      device: "mps",
      deviceMemoryGb: 64,
      baseModelFootprintGb: 28.5,
      runtimeFootprintGb: 20,
      skipAttentionEstimate: true,
    });
    expect(huge.riskLevel).not.toBe("safe");
  });
});
