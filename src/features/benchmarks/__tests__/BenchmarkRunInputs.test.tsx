import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { BenchmarkRunPayload } from "../../../types";
import { BenchmarkRunHeader } from "../BenchmarkRunInputs";

const draft = { mode: "perplexity" } as BenchmarkRunPayload;

const render = (evalModesOffered?: boolean) =>
  renderToStaticMarkup(
    <BenchmarkRunHeader
      benchmarkDraft={draft}
      benchmarkOption={null}
      benchmarkPromptId="short"
      onBenchmarkDraftChange={() => undefined}
      onBenchmarkPromptIdChange={() => undefined}
      onShowBenchmarkPickerChange={() => undefined}
      evalModesOffered={evalModesOffered}
    />,
  );

describe("Benchmark modes off Apple Silicon (B0473)", () => {
  it("offers perplexity and task accuracy on Apple Silicon", () => {
    const html = render(true);
    expect(html).toContain('value="perplexity"');
    expect(html).toContain('value="task_accuracy"');
  });

  it("offers Throughput only elsewhere, with its prompt preset", () => {
    const html = render(false);
    expect(html).not.toContain('value="perplexity"');
    expect(html).not.toContain('value="task_accuracy"');
    expect(html).toContain("Prompt preset");
  });
});
