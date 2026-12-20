import { useTranslation } from "react-i18next";
import type { BenchmarkRunPayload } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import { BENCHMARK_PROMPTS } from "../../constants";
import { sizeLabel } from "../../utils";

export interface BenchmarkRunHeaderProps {
  benchmarkDraft: BenchmarkRunPayload;
  benchmarkOption: ChatModelOption | null;
  benchmarkPromptId: string;
  onBenchmarkDraftChange: <K extends keyof BenchmarkRunPayload>(key: K, value: BenchmarkRunPayload[K]) => void;
  onBenchmarkPromptIdChange: (id: string) => void;
  onShowBenchmarkPickerChange: (open: boolean) => void;
  /** Perplexity and task accuracy run in the MLX worker only, so they are offered on Apple Silicon only (B0473). */
  evalModesOffered?: boolean;
}

/** The benchmark model card, the mode and the prompt preset (moved out of BenchmarkRunTab, UX declutter phase 8). */
export function BenchmarkRunHeader({
  benchmarkDraft,
  benchmarkOption,
  benchmarkPromptId,
  onBenchmarkDraftChange,
  onBenchmarkPromptIdChange,
  onShowBenchmarkPickerChange,
  evalModesOffered = true,
}: BenchmarkRunHeaderProps) {
  const { t } = useTranslation("common");
  const mode = evalModesOffered ? benchmarkDraft.mode ?? "throughput" : "throughput";
  return (
    <div className="benchmark-run-header-grid">
      <label className="field">
        {t("benchmarkTab.modelLabel", { defaultValue: "Benchmark model" })}
        <div className="model-selected-card">
          <div className="model-selected-info">
            <strong>{benchmarkOption?.label ?? benchmarkDraft.modelName ?? t("benchmarkTab.selectAModel", { defaultValue: "Select a model" })}</strong>
            <div className="model-selected-meta">
              {benchmarkOption?.format ? <span className="badge muted">{benchmarkOption.format}</span> : null}
              {benchmarkOption?.sizeGb ? <span className="badge muted">{sizeLabel(benchmarkOption.sizeGb)}</span> : null}
            </div>
          </div>
          <button className="secondary-button" type="button" onClick={() => onShowBenchmarkPickerChange(true)}>
            {t("benchmarkTab.change", { defaultValue: "Change" })}
          </button>
        </div>
      </label>
      <div className="benchmark-run-mode-stack">
        <label className="field">
          {t("benchmarkTab.mode", { defaultValue: "Benchmark mode" })}
          <select
            className="text-input"
            value={mode}
            onChange={(event) => onBenchmarkDraftChange("mode", event.target.value as any)}
          >
            <option value="throughput">{t("benchmarkTab.modeThroughput", { defaultValue: "Throughput (tok/s)" })}</option>
            {evalModesOffered ? (
              <>
                <option value="perplexity">{t("benchmarkTab.modePerplexity", { defaultValue: "Perplexity (quality)" })}</option>
                <option value="task_accuracy">{t("benchmarkTab.modeTaskAccuracy", { defaultValue: "Task Accuracy (MMLU / HellaSwag)" })}</option>
              </>
            ) : null}
          </select>
        </label>
        {mode === "throughput" ? (
          <label className="field">
            {t("benchmarkTab.promptPreset", { defaultValue: "Prompt preset" })}
            <select
              className="text-input"
              value={benchmarkPromptId}
              onChange={(event) => onBenchmarkPromptIdChange(event.target.value)}
            >
              {BENCHMARK_PROMPTS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {t(`benchmarkTab.promptPresets.${preset.id}`, { defaultValue: preset.label })}
                </option>
              ))}
            </select>
          </label>
        ) : null}
      </div>
    </div>
  );
}

export interface BenchmarkModeFieldsProps {
  benchmarkDraft: BenchmarkRunPayload;
  benchmarkPromptId: string;
  onBenchmarkDraftChange: <K extends keyof BenchmarkRunPayload>(key: K, value: BenchmarkRunPayload[K]) => void;
}

/** The fields of the chosen mode (dataset, task) and what the run will measure. */
export function BenchmarkModeFields({ benchmarkDraft, benchmarkPromptId, onBenchmarkDraftChange }: BenchmarkModeFieldsProps) {
  const { t } = useTranslation("common");
  const selectedPrompt = BENCHMARK_PROMPTS.find((p) => p.id === benchmarkPromptId) ?? BENCHMARK_PROMPTS[0];
  return (
    <>
      {benchmarkDraft.mode === "perplexity" ? (
        <div className="field-grid">
          <label>
            {t("benchmarkTab.dataset", { defaultValue: "Dataset" })}
            <select
              className="text-input"
              value={benchmarkDraft.perplexityDataset ?? "wikitext-2"}
              onChange={(event) => onBenchmarkDraftChange("perplexityDataset", event.target.value as any)}
            >
              <option value="wikitext-2">WikiText-2</option>
            </select>
          </label>
          <label>
            {t("benchmarkTab.samples", { defaultValue: "Samples" })}
            <input
              className="text-input"
              type="number"
              min="8"
              max="1024"
              step="8"
              value={benchmarkDraft.perplexityNumSamples ?? 64}
              onChange={(event) => onBenchmarkDraftChange("perplexityNumSamples", Number(event.target.value) as any)}
            />
          </label>
        </div>
      ) : null}
      {benchmarkDraft.mode === "task_accuracy" ? (
        <div className="field-grid">
          <label>
            {t("benchmarkTab.task", { defaultValue: "Task" })}
            <select
              className="text-input"
              value={benchmarkDraft.taskName ?? "mmlu"}
              onChange={(event) => onBenchmarkDraftChange("taskName", event.target.value as any)}
            >
              <option value="mmlu">{t("benchmarkTab.taskMmlu", { defaultValue: "MMLU (multiple choice)" })}</option>
              <option value="hellaswag">{t("benchmarkTab.taskHellaswag", { defaultValue: "HellaSwag (sentence completion)" })}</option>
            </select>
          </label>
          <label>
            {t("benchmarkTab.questions", { defaultValue: "Questions" })}
            <input
              className="text-input"
              type="number"
              min="10"
              max="5000"
              step="10"
              value={benchmarkDraft.taskLimit ?? 100}
              onChange={(event) => onBenchmarkDraftChange("taskLimit", Number(event.target.value) as any)}
            />
          </label>
        </div>
      ) : null}

      {selectedPrompt && (!benchmarkDraft.mode || benchmarkDraft.mode === "throughput") ? (
        <div className="callout quiet benchmark-prompt-preview">
          <span className="eyebrow">{t("benchmarkTab.prompt", { defaultValue: "Prompt" })}</span>
          <p>{selectedPrompt.prompt ?? selectedPrompt.label}</p>
        </div>
      ) : null}
      {benchmarkDraft.mode === "perplexity" ? (
        <div className="callout quiet benchmark-prompt-preview">
          <span className="eyebrow">{t("benchmarkTab.perplexity", { defaultValue: "Perplexity" })}</span>
          <p>{t("benchmarkTab.perplexityDescription", { defaultValue: "Measures how well the model predicts text. Lower is better. Compares real quality loss across quantization levels." })}</p>
        </div>
      ) : null}
      {benchmarkDraft.mode === "task_accuracy" ? (
        <div className="callout quiet benchmark-prompt-preview">
          <span className="eyebrow">{t("benchmarkTab.taskAccuracy", { defaultValue: "Task Accuracy" })}</span>
          <p>{t("benchmarkTab.taskAccuracyDescription", { defaultValue: "Runs multiple-choice questions and scores the model's answers. Higher accuracy is better." })}</p>
          <p className="muted-text">{t("benchmarkTab.scoring.note", { defaultValue: "The answer is the choice letter the model scores highest as its next token. Runs saved before this change generated the answer as text; their accuracy is not comparable with new runs." })}</p>
        </div>
      ) : null}
    </>
  );
}
