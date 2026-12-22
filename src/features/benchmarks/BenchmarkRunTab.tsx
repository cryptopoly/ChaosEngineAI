import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { PerformancePreview } from "../../components/PerformancePreview";
import { RuntimeControls } from "../../components/RuntimeControls";
import { StudioShell } from "../../components/StudioShell";
import { Disclosure } from "../../components/Disclosure";
import { RunEstimateStrip, memoryRisk } from "../../components/RunEstimateStrip";
import { changedCount, summaryLine } from "../../components/studioSummary";
import type { BenchmarkCancelOutcome, BenchmarkResult, BenchmarkRunPayload, LibraryItem, PreviewMetrics, StrategyInstallLog, SystemStats } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import type { MtplxJobState } from "../../api";
import type { TensorfoldLaunchControls } from "../../components/tensorfoldSupport";
import { latestRunSpeedComparison } from "../../utils/benchmarkCompare";
import { BenchmarkRunSummary } from "./BenchmarkRunSummary";
import { BenchmarkModeFields, BenchmarkRunHeader } from "./BenchmarkRunInputs";
import { BenchmarkResultModal } from "./BenchmarkResultModal";
import { BenchmarkModelPicker } from "./BenchmarkModelPicker";
import { contextLabel } from "../../components/launchSettingsSummary";
import { PlayIcon } from "../../components/icons/ActionIcons";
import "./benchmarks.css";

/** The values the Expert group counts as changed and puts back on Reset. */
const EXPERT_KEYS = ["contextTokens", "maxTokens", "fusedAttention", "fitModelInMemory"] as const;
export type BenchmarkExpertDefaults = Partial<Pick<BenchmarkRunPayload, (typeof EXPERT_KEYS)[number]>>;

export interface BenchmarkRunTabProps {
  workspace: {
    benchmarks: BenchmarkResult[];
    library: LibraryItem[];
    system: {
      availableMemoryGb: number;
      totalMemoryGb: number;
      gpuVramTotalGb?: number | null;
      availableCacheStrategies: SystemStats["availableCacheStrategies"];
      llamaServerTurboPath?: string | null;
      dflash?: SystemStats["dflash"];
      mtplx?: SystemStats["mtplx"];
    };
  };
  threadModelOptions: ChatModelOption[];
  benchmarkDraft: BenchmarkRunPayload;
  benchmarkOption: ChatModelOption | null;
  benchmarkPromptId: string;
  preview: PreviewMetrics;
  busy: boolean;
  busyAction: string | null;
  benchmarkStartedAt: number | null;
  benchmarkError: string | null;
  /** Cancel was pressed; the dialog waits for the backend to confirm the stop. */
  benchmarkCancelling?: boolean;
  /** Set when the last run ended by Cancel. */
  benchmarkCancelOutcome?: BenchmarkCancelOutcome | null;
  showBenchmarkPicker: boolean;
  showBenchmarkModal: boolean;
  installingPackage: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  tensorfold?: TensorfoldLaunchControls;
  /** FU-056 follow-up: forwarded to ``RuntimeControls`` so the MTPLX
   * block hides on non-Apple-Silicon hosts. */
  isAppleSilicon?: boolean;
  /** What the draft starts from (the launch settings and the default token limit): the Expert group's "changed"
   * mark and Reset. Omitted: no mark and no Reset. */
  expertDefaults?: BenchmarkExpertDefaults;
  onBenchmarkDraftChange: <K extends keyof BenchmarkRunPayload>(key: K, value: BenchmarkRunPayload[K]) => void;
  onBenchmarkPromptIdChange: (id: string) => void;
  onBenchmarkModelKeyChange: (key: string) => void;
  onBenchmarkDraftUpdate: (updater: (current: BenchmarkRunPayload) => BenchmarkRunPayload) => void;
  onRunBenchmark: () => void;
  onCancelBenchmark: () => void;
  onShowBenchmarkPickerChange: (open: boolean) => void;
  onShowBenchmarkModalChange: (open: boolean) => void;
  onSelectedBenchmarkIdChange: (id: string) => void;
  onCompareBenchmarkIdChange: (id: string) => void;
  onActiveTabChange: (tab: string) => void;
  onInstallPackage: (strategyId: string) => Promise<void>;
}

/**
 * Run Benchmark on the split Studio layout (UX declutter phase 8): model, mode and prompt on the left with the
 * presets, the sliders and switches under Expert, and the Run button pinned in the cost strip; the expected
 * performance and the latest run on the right.
 */
export function BenchmarkRunTab({
  workspace,
  threadModelOptions,
  benchmarkDraft,
  benchmarkOption,
  benchmarkPromptId,
  preview,
  busy,
  busyAction,
  benchmarkStartedAt,
  benchmarkError,
  benchmarkCancelling = false,
  benchmarkCancelOutcome = null,
  showBenchmarkPicker,
  showBenchmarkModal,
  installingPackage,
  installLogs,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfold,
  isAppleSilicon = false,
  expertDefaults,
  onBenchmarkDraftChange,
  onBenchmarkPromptIdChange,
  onBenchmarkModelKeyChange,
  onBenchmarkDraftUpdate,
  onRunBenchmark,
  onCancelBenchmark,
  onShowBenchmarkPickerChange,
  onShowBenchmarkModalChange,
  onSelectedBenchmarkIdChange,
  onCompareBenchmarkIdChange,
  onActiveTabChange,
  onInstallPackage,
}: BenchmarkRunTabProps) {
  const { t } = useTranslation("common");
  const { t: ts } = useTranslation("studio");
  const latestRun = workspace.benchmarks[0] ?? null;
  const { previous: prevForModel, fastest: fastestRun } = latestRunSpeedComparison(workspace.benchmarks);
  // Perplexity and task accuracy exist in the MLX worker only; a GGUF model answered with a 400
  // after it had been loaded.
  // No MLX model can exist off Apple Silicon, so a saved eval mode falls back to Throughput there (B0473).
  const evalMode = benchmarkDraft.mode === "perplexity" || benchmarkDraft.mode === "task_accuracy";
  useEffect(() => {
    if (!isAppleSilicon && evalMode) onBenchmarkDraftChange("mode", "throughput");
  }, [isAppleSilicon, evalMode, onBenchmarkDraftChange]);
  const evalNeedsMlx =
    (benchmarkDraft.mode === "perplexity" || benchmarkDraft.mode === "task_accuracy") &&
    (benchmarkOption?.format ?? "").toUpperCase() === "GGUF";

  const latestRunSummary = latestRun ? (
    <BenchmarkRunSummary latestRun={latestRun} prevForModel={prevForModel} fastestRun={fastestRun} />
  ) : null;

  const expertChanged = expertDefaults ? changedCount(benchmarkDraft, expertDefaults, EXPERT_KEYS) : undefined;
  const resetExpert = expertDefaults
    ? () => onBenchmarkDraftUpdate((current) => ({ ...current, ...expertDefaults }))
    : undefined;
  const expertSummary = summaryLine([
    t("benchmarkTab.expertContextShort", { value: contextLabel(benchmarkDraft.contextTokens), defaultValue: "{value} context" }),
    t("benchmarkTab.expertMaxTokens", { value: benchmarkDraft.maxTokens.toLocaleString(), defaultValue: "{value} tokens max" }),
  ]);

  // The same figures as the performance card: the picked file's size plus the cache, against the card on an
  // NVIDIA host and system memory otherwise. No model, no numbers (D-105 C).
  const peakGb = benchmarkOption ? (benchmarkOption.sizeGb ?? preview.diskSizeGb) + preview.optimizedCacheGb : null;
  const totalGb = benchmarkOption
    ? preview.memory?.kind === "vram" ? preview.memory.totalGb : workspace.system.totalMemoryGb
    : null;

  return (
    <div className="content-grid benchmark-studio-page">
      <div className="span-2 benchmark-run-studio">
        <StudioShell
          studioId="benchmark-run"
          layout="split"
          header={
            <BenchmarkRunHeader
              benchmarkDraft={benchmarkDraft}
              benchmarkOption={benchmarkOption}
              benchmarkPromptId={benchmarkPromptId}
              onBenchmarkDraftChange={onBenchmarkDraftChange}
              onBenchmarkPromptIdChange={onBenchmarkPromptIdChange}
              onShowBenchmarkPickerChange={onShowBenchmarkPickerChange}
              evalModesOffered={isAppleSilicon}
            />
          }
          inputs={
            <div className="benchmark-run-inputs">
              <BenchmarkModeFields
                benchmarkDraft={benchmarkDraft}
                benchmarkPromptId={benchmarkPromptId}
                onBenchmarkDraftChange={onBenchmarkDraftChange}
              />
              {evalNeedsMlx ? (
                <div className="callout warning compact-callout" role="status">
                  <p>{t("benchmarkTab.evalNeedsMlx", { defaultValue: "Perplexity and task accuracy run on MLX models only. Pick an MLX model, or switch the mode to Throughput." })}</p>
                </div>
              ) : null}
            </div>
          }
          presets={
            <RuntimeControls
              settings={benchmarkDraft}
              onChange={onBenchmarkDraftChange}
              maxContext={benchmarkOption?.maxContext}
              diskSizeGb={benchmarkOption?.sizeGb}
              preview={preview}
              availableMemoryGb={workspace.system.availableMemoryGb}
              totalMemoryGb={workspace.system.totalMemoryGb}
              gpuVramTotalGb={workspace.system.gpuVramTotalGb}
              availableCacheStrategies={workspace.system.availableCacheStrategies}
              dflashInfo={workspace.system.dflash}
              selectedBackend={benchmarkOption?.backend}
              selectedModelRef={benchmarkOption?.modelRef}
              selectedCanonicalRepo={benchmarkOption?.canonicalRepo}
              selectedModelName={benchmarkOption?.model}
              selectedMtpHeads={benchmarkOption?.mtpHeads}
              onInstallPackage={onInstallPackage}
              installingPackage={installingPackage}
              installLogs={installLogs}
              turboInstalled={Boolean(workspace.system.llamaServerTurboPath)}
              showTemperature={false}
              showPreview={false}
              renderTuning={(tuning) => (
                <Disclosure
                  id="expert"
                  title={ts("disclosure.expert", { defaultValue: "Expert" })}
                  summary={expertSummary}
                  changed={expertChanged}
                  onReset={resetExpert}
                >
                  <div className="benchmark-run-expert">{tuning}</div>
                </Disclosure>
              )}
            />
          }
          estimate={
            <RunEstimateStrip
              hideUnknown
              seconds={null}
              // CHAT-17: the performance card's "Needs ... GB" line is the page's one memory figure; the strip keeps
              // only its colour from the peak.
              peakGb={null}
              totalGb={totalGb}
              diskMb={null}
              basis={null}
              risk={memoryRisk(peakGb, totalGb, "safe")}
              action={
                <button className="primary-button benchmark-run-btn" type="button" onClick={() => void onRunBenchmark()} disabled={busy || evalNeedsMlx}>
                  {busy
                    ? t("benchmarkTab.running", { defaultValue: "Running..." })
                    : (
                      <>
                        <PlayIcon aria-hidden="true" />
                        {t("benchmarkTab.runBenchmarkLabel", { defaultValue: "Run benchmark" })}
                      </>
                    )}
                </button>
              }
            />
          }
          results={
            <div className="benchmark-run-results">
              {benchmarkOption ? (
                <PerformancePreview
                  preview={preview}
                  availableMemoryGb={workspace.system.availableMemoryGb}
                  totalMemoryGb={workspace.system.totalMemoryGb}
                  gpuVramTotalGb={workspace.system.gpuVramTotalGb}
                  // The picked file's own size, as the Chat load dialog uses: the preview's estimate can be
                  // another variant's (32 GB beside a 3.8 GB 1-bit GGUF, with a "will not start" warning).
                  actualDiskSizeGb={benchmarkOption.sizeGb ?? undefined}
                />
              ) : (
                // Numbers for no model (speed, disk, quality, fit) are not shown (D-105 C).
                <div className="callout quiet benchmark-preview-empty">
                  <p className="muted-text">
                    {t("benchmarkTab.previewNeedsModel", {
                      defaultValue: "Pick a model to see its expected speed, memory and fit.",
                    })}
                  </p>
                </div>
              )}

              {latestRun ? (
                <div className="benchmark-last-run-card">
                  {latestRunSummary}

                  <div className="button-row">
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => {
                        onSelectedBenchmarkIdChange(latestRun.id);
                        if (prevForModel) onCompareBenchmarkIdChange(prevForModel.id);
                        onActiveTabChange("benchmark-history");
                      }}
                    >
                      {t("benchmarkTab.viewInHistory", { defaultValue: "View in History" })}
                    </button>
                  </div>
                </div>
              ) : (
                <div className="empty-state">
                  <p>{t("benchmarkTab.noRunsYet", { defaultValue: "No benchmark runs yet. Pick a model, then press Run benchmark." })}</p>
                </div>
              )}

              <Disclosure
                id="bench-approach"
                title={t("benchmarkTab.approachTitle", { defaultValue: "Benchmarking approach" })}
              >
                <p className="muted-text benchmark-approach">
                  {t("benchmarkTab.approachBody", { defaultValue: "ChaosEngineAI loads the chosen runtime profile if needed, runs a consistent prompt, captures decode speed and response time, then stores the result so you can compare later runs side by side." })}
                </p>
              </Disclosure>
            </div>
          }
        />
      </div>

      {showBenchmarkModal ? (
        <BenchmarkResultModal
          busyAction={busyAction}
          benchmarkStartedAt={benchmarkStartedAt}
          benchmarkError={benchmarkError}
          benchmarkCancelling={benchmarkCancelling}
          benchmarkCancelOutcome={benchmarkCancelOutcome}
          benchmarkDraft={benchmarkDraft}
          benchmarkPromptId={benchmarkPromptId}
          modelName={benchmarkOption?.model ?? undefined}
          latestRunCard={latestRunSummary}
          onCancelBenchmark={onCancelBenchmark}
          onShowBenchmarkModalChange={onShowBenchmarkModalChange}
        />
      ) : null}
      <BenchmarkModelPicker
        showBenchmarkPicker={showBenchmarkPicker}
        system={workspace.system}
        threadModelOptions={threadModelOptions}
        benchmarkOption={benchmarkOption}
        benchmarkDraft={benchmarkDraft}
        preview={preview}
        installingPackage={installingPackage}
        installLogs={installLogs}
        onInstallMtplx={onInstallMtplx}
        installingMtplx={installingMtplx}
        mtplxJob={mtplxJob}
        tensorfold={tensorfold}
        isAppleSilicon={isAppleSilicon}
        onBenchmarkModelKeyChange={onBenchmarkModelKeyChange}
        onBenchmarkDraftChange={onBenchmarkDraftChange}
        onBenchmarkDraftUpdate={onBenchmarkDraftUpdate}
        onShowBenchmarkPickerChange={onShowBenchmarkPickerChange}
        onInstallPackage={onInstallPackage}
      />
    </div>
  );
}
