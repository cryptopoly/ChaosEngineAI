import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { PerformancePreview } from "../PerformancePreview";
import { emptyWorkspace } from "../../defaults";

const base = { ...emptyWorkspace.preview, baselineCacheGb: 4, optimizedCacheGb: 1.8, estimatedTokS: 30 };
const render = (bits: number, qualityPercent: number) =>
  renderToStaticMarkup(
    <PerformancePreview preview={{ ...base, bits, qualityPercent }} availableMemoryGb={32} totalMemoryGb={64} />,
  );

describe("PerformancePreview quality", () => {
  it("marks the quality of a compressed cache as an estimate", () => {
    const html = render(3, 97.6);
    expect(html).toContain("97.6%");
    expect(html).toContain('data-testid="perf-quality-estimate"');
  });

  it("shows no estimate mark for the full-precision cache, which is the reference", () => {
    expect(render(0, 100)).not.toContain('data-testid="perf-quality-estimate"');
  });
});

describe("PerformancePreview memory bar", () => {
  const withMemory = (overrides: Partial<typeof base> & Record<string, unknown> = {}, props: Record<string, unknown> = {}) =>
    renderToStaticMarkup(
      <PerformancePreview
        preview={{
          ...base,
          bits: 0,
          qualityPercent: 100,
          diskSizeGb: 15,
          memory: { kind: "metal", limitGb: 51.8, totalGb: 64, freeGb: null },
          ...overrides,
        }}
        availableMemoryGb={38.6}
        totalMemoryGb={64}
        {...props}
      />,
    );

  it("splits the bar into what is in use now, the model and the cache, and says what it needs", () => {
    const html = withMemory({ optimizedCacheGb: 25.3 }, { fitCacheGb: 25.3, actualDiskSizeGb: 15 });
    expect(html).toContain("In use now 25.4 GB");
    expect(html).toContain("Model 15.0 GB");
    expect(html).toContain("Cache 25.3 GB");
    expect(html).toContain("Needs 40.3 GB. 38.6 GB free now. GPU limit 51.8 GB.");
  });

  it("warns when the launch is more than the free memory right now, without saying it cannot start", () => {
    const html = withMemory({ optimizedCacheGb: 25.3 }, { fitCacheGb: 25.3, actualDiskSizeGb: 15 });
    expect(html).toContain("More than the free memory right now");
    expect(html).not.toContain("will not start as set");
  });

  it("says so plainly when the launch is more than the ceiling allows", () => {
    const html = withMemory({ optimizedCacheGb: 40 }, { fitCacheGb: 40, actualDiskSizeGb: 15 });
    expect(html).toContain("will not start as set");
  });

  it("counts the runtime share the fit badge adds on a Mac", () => {
    // B1416: 15 GB of weights + 1.5 GB runtime + 2 GB cache, as helpers/fit.py's CHAT_RUNTIME_SHARE counts it.
    const html = withMemory({ optimizedCacheGb: 2 }, { actualDiskSizeGb: 15 });
    expect(html).toContain("Model and runtime 16.5 GB");
    expect(html).toContain("Needs 18.5 GB.");
  });

  it("measures an NVIDIA host against the card, not system RAM", () => {
    const html = withMemory(
      { optimizedCacheGb: 3, memory: { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 20 } },
      { actualDiskSizeGb: 15 },
    );
    expect(html).toContain("In use now 4.0 GB");
    expect(html).toContain("Card memory 24.0 GB");
  });

  it("counts what llama.cpp holds on the card for a dense GGUF, not the whole file", () => {
    // gemma-4-31B qat q4_0: an 18 GB file of which the input embeddings stay in system RAM.
    const html = withMemory(
      { optimizedCacheGb: 1.4, cardNeed: { gpuGb: 18.5, hostGb: 1.3 }, memory: { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 23.3 } },
      { actualDiskSizeGb: 16.4 },
    );
    expect(html).toContain("Model 17.1 GB");
    expect(html).toContain("Needs 18.5 GB.");
    expect(html).toContain("1.3 GB of embeddings stays in system RAM (llama.cpp always keeps these on the CPU).");
  });

  describe("a mixture of experts larger than the card", () => {
    // A 36 GB mixture of experts on a 24 GB card: about 22 GB on the card with 15 blocks' experts in RAM.
    const offload = {
      blocks: 40, moeLayers: 40, expertGb: 32, autoCpuLayers: 15, gpuGb: 22, ramGb: 12.4, freeGpuGb: 23.3,
      allGpuGb: 34, hostGb: 0.4, expertGbByLayer: Array.from({ length: 40 }, () => 0.8),
    };
    const moe = (props: Record<string, unknown> = {}) => withMemory(
      { optimizedCacheGb: 0.2, moeOffload: offload, memory: { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 23.3 } },
      { actualDiskSizeGb: 36, ...props },
    );

    it("counts only the card's share on Automatic, so it does not say the launch cannot start", () => {
      const html = moe();
      expect(html).toContain("Model 21.8 GB");
      expect(html).toContain("Needs 22.0 GB.");
      // The RAM line tells the embeddings llama.cpp always keeps on the CPU from experts moved there.
      expect(html).toContain("0.4 GB of embeddings stays in system RAM (llama.cpp always keeps these on the CPU).");
      expect(html).toContain("12.0 GB of experts waits in system RAM.");
      expect(html).not.toContain("will not start as set");
    });

    it("follows the expert count chosen on the slider", () => {
      expect(moe({ moeCpuLayers: 20 })).toContain("Needs 18.0 GB.");
      expect(moe({ moeCpuLayers: 0 })).toContain("will not start as set");
    });
  });
});

describe("PerformancePreview measured speed", () => {
  const measured = (extra: Record<string, unknown>) =>
    renderToStaticMarkup(
      <PerformancePreview
        preview={{ ...base, bits: 0, qualityPercent: 100, estimatedTokS: 126.7, speedSource: "measured", ...extra }}
        availableMemoryGb={32}
        totalMemoryGb={64}
      />,
    );
  const at8k = { contextTokens: 8192, cacheBits: 0, speculativeDecoding: false, vision: true, moeCpuLayers: null };

  it("labels the speed with the settings it was measured at and keeps the verdict when they match", () => {
    const html = measured({ measuredSettings: at8k, measuredSettingsMatch: true });
    expect(html).toContain("126.7 tok/s");
    expect(html).toContain("measured at 8K, f16, Vision on");
    expect(html).toContain("Very fast");
  });

  it("says the speed was measured at different settings and drops the verdict", () => {
    const html = measured({
      measuredSettings: { ...at8k, speculativeDecoding: true, moeCpuLayers: 6 },
      measuredSettingsMatch: false,
    });
    expect(html).toContain("measured at different settings (8K, f16, speculative, Vision on, 6 expert layers in RAM)");
    expect(html).not.toContain("Very fast");
  });

  it("says settings unknown for runs saved before the settings were kept", () => {
    const html = measured({ measuredSettings: null });
    expect(html).toContain("measured, settings unknown");
    expect(html).not.toContain("Very fast");
  });
});

describe("PerformancePreview expert layers on the CPU", () => {
  const card = { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 22.5 };
  const moe = (autoCpuLayers: number | null) => ({
    blocks: 40, moeLayers: 40, expertGb: 28, autoCpuLayers, gpuGb: 22, ramGb: 12, freeGpuGb: 22.5,
  });
  const render = (preview: Record<string, unknown>, moeCpuLayers: number | null = null) =>
    renderToStaticMarkup(
      <PerformancePreview
        preview={{ ...base, bits: 0, qualityPercent: 100, diskSizeGb: 33.5, memory: card, ...preview } as typeof base}
        availableMemoryGb={50}
        totalMemoryGb={64}
        gpuVramTotalGb={24}
        moeCpuLayers={moeCpuLayers}
      />,
    );

  it("notes it from a tenth of the expert layers", () => {
    const html = render({ moeOffload: moe(7) });
    expect(html).toContain("About 7 of 40 expert layers will run on the CPU, so replies will be somewhat slower.");
    expect(html).toContain("perf-preview__offload--note");
  });

  it("warns from a quarter of them, for the chosen count as for Automatic", () => {
    expect(render({ moeOffload: moe(11) })).toContain("About 11 of 40 expert layers will run on the CPU. Expect noticeably slower replies.");
    expect(render({ moeOffload: moe(2) }, 30)).toContain("About 30 of 40 expert layers");
  });

  it("says nothing when everything fits on the GPU", () => {
    expect(render({ moeOffload: moe(0) })).not.toContain('data-testid="perf-offload"');
    expect(render({ moeOffload: moe(2) })).not.toContain('data-testid="perf-offload"');
    expect(render({ cardNeed: { gpuGb: 12, hostGb: 0.5 } })).not.toContain('data-testid="perf-offload"');
  });

  it("warns for a dense model the card cannot hold", () => {
    expect(render({ cardNeed: { gpuGb: 30, hostGb: 0.5 } })).toContain("Not all of this model fits on the GPU");
    // Over the usable figure (22.5 free less llama.cpp's 1 GB) though under the free memory: it spills too.
    expect(render({ cardNeed: { gpuGb: 22.0, hostGb: 0.5 } })).toContain("Not all of this model fits on the GPU");
  });

  it("counts what llama.cpp's fit moves when a picked count leaves too much on the card", () => {
    // "None, all on the GPU" with Fit in memory on still loads with Automatic's layers in RAM.
    expect(render({ moeOffload: moe(5) }, 0)).toContain("About 5 of 40 expert layers will run on the CPU");
    const fitOff = renderToStaticMarkup(
      <PerformancePreview
        preview={{ ...base, bits: 0, qualityPercent: 100, diskSizeGb: 33.5, memory: card, moeOffload: moe(5) } as typeof base}
        availableMemoryGb={50} totalMemoryGb={64} gpuVramTotalGb={24} moeCpuLayers={0} fitEnabled={false}
      />,
    );
    expect(fitOff).not.toContain('data-testid="perf-offload"');
  });
});

describe("PerformancePreview fit label against the free card memory", () => {
  // Qwen4-35B-A3B Q4_K_M, q8_0 at 32K, speculative on, every expert on the GPU: 22.4 GB on the card, 23.0 GB free.
  const offload = {
    blocks: 40, moeLayers: 40, expertGb: 17, autoCpuLayers: 2, gpuGb: 21.6, ramGb: 13.9, freeGpuGb: 23.0,
    allGpuGb: 22.4, hostGb: 13.1, expertGbByLayer: Array.from({ length: 40 }, () => 0.42),
  };
  const render = (moeCpuLayers: number | null) => renderToStaticMarkup(
    <PerformancePreview
      preview={{
        ...base, bits: 8, qualityPercent: 100, diskSizeGb: 33.5, optimizedCacheGb: 0.5, moeOffload: offload,
        memory: { kind: "vram", limitGb: 24, totalGb: 24, freeGb: 23.0, reclaimableGb: 0 },
      } as typeof base}
      availableMemoryGb={50} totalMemoryGb={64} gpuVramTotalGb={24} moeCpuLayers={moeCpuLayers}
    />,
  );

  it("says None will not fit in the free memory now, as the pre-load check does", () => {
    const html = render(0);
    expect(html).toContain("Won&#x27;t fit in free memory now");
    expect(html).toContain("22.0 GB is usable now");
    expect(html).not.toContain(">Tight fit<");
  });

  it("judges Automatic's split, which leaves the margin free", () => {
    expect(render(null)).toContain(">Tight fit<");
  });
});
