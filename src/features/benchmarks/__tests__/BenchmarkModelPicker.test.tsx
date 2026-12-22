import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { emptyLaunchPreferences, emptyPreview } from "../../../defaults";
import type { BenchmarkRunPayload, PreviewMetrics } from "../../../types";
import type { ChatModelOption } from "../../../types/chat";
import { BenchmarkModelPicker, type BenchmarkModelPickerProps } from "../BenchmarkModelPicker";

const MODEL = "ggml-org/Qwen3.6-35B-A3B-GGUF";
const option = {
  key: MODEL, label: "Qwen3.6 35B A3B", model: MODEL, modelRef: MODEL, source: "catalog", backend: "llama.cpp",
  maxContext: 32768, group: "",
} as unknown as ChatModelOption;
const preview = {
  ...emptyPreview,
  moeOffload: { blocks: 40, moeLayers: 40, expertGb: 16.9, autoCpuLayers: 5, gpuGb: 10.9, ramGb: 9.1, freeGpuGb: 20 },
} as PreviewMetrics;

const render = (chosen: Partial<BenchmarkRunPayload>) =>
  renderToStaticMarkup(
    <BenchmarkModelPicker
      showBenchmarkPicker
      system={{ availableMemoryGb: 64, totalMemoryGb: 96, gpuVramTotalGb: 24 } as BenchmarkModelPickerProps["system"]}
      threadModelOptions={[option]}
      benchmarkOption={option}
      benchmarkDraft={{ ...emptyLaunchPreferences, ...chosen } as BenchmarkRunPayload}
      preview={preview}
      installingPackage={null}
      isAppleSilicon={false}
      onBenchmarkModelKeyChange={() => undefined}
      onBenchmarkDraftChange={() => undefined}
      onBenchmarkDraftUpdate={() => undefined}
      onShowBenchmarkPickerChange={() => undefined}
      onInstallPackage={async () => undefined}
    />,
  );

describe("Experts in system RAM for a benchmark (BC-17)", () => {
  it("the slider shows the count the run will use, not Automatic", () => {
    const html = render({ moeCpuLayers: 12, moeCpuLayersFor: MODEL });
    expect(html).toContain("Experts in system RAM");
    expect(html).toContain("12 of 40 layers");
    expect(html).not.toContain("Automatic (about 5 of 40 layers)");
  });

  it("a count chosen for another model stays Automatic here", () => {
    const html = render({ moeCpuLayers: 12, moeCpuLayersFor: "other/model" });
    expect(html).toContain("Automatic (about 5 of 40 layers)");
  });
});
