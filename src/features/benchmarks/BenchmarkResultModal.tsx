import { useId, useRef, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { LiveProgress, type LiveProgressPhase } from "../../components/LiveProgress";
import type { BenchmarkCancelOutcome, BenchmarkRunPayload } from "../../types";
import { focusOnMount } from "../../utils/focusOnMount";
import { benchmarkPhaseIds, countedItems } from "../../utils/jobProgress";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import { useGenerationProgress } from "../../hooks/useGenerationProgress";

export interface BenchmarkResultModalProps {
  busyAction: string | null;
  benchmarkStartedAt: number | null;
  benchmarkError: string | null;
  benchmarkCancelling: boolean;
  benchmarkCancelOutcome: BenchmarkCancelOutcome | null;
  benchmarkDraft: BenchmarkRunPayload;
  benchmarkPromptId: string;
  /** The model's name, the progress subtitle. */
  modelName?: string;
  /** The latest run's card, shown once the run is complete. */
  latestRunCard: ReactNode;
  onCancelBenchmark: () => void;
  onShowBenchmarkModalChange: (open: boolean) => void;
}

/** The run dialog: live progress with Cancel, then the result, the error or what Cancel did (moved out of BenchmarkRunTab). */
export function BenchmarkResultModal({
  busyAction,
  benchmarkStartedAt,
  benchmarkError,
  benchmarkCancelling,
  benchmarkCancelOutcome,
  benchmarkDraft,
  benchmarkPromptId,
  modelName,
  latestRunCard,
  onCancelBenchmark,
  onShowBenchmarkModalChange,
}: BenchmarkResultModalProps) {
  const { t } = useTranslation("common");
  const benchmarkRunning = busyAction === "Running benchmark..." && Boolean(benchmarkStartedAt);
  // Focus stays in the dialog; Escape closes it once the run is over, a running one keeps its Cancel button (FE-5).
  const dialogRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useDialogFocus(dialogRef, { onEscape: busyAction === "Running benchmark..." ? undefined : () => onShowBenchmarkModalChange(false) });
  // The run's own progress: phase and items done. Nothing in the dialog is timed.
  const benchmarkProgress = useGenerationProgress("benchmark", benchmarkRunning);
  const runMode = benchmarkDraft.mode ?? "throughput";
  const progressPhaseLabels: Record<string, string> = {
    loading: t("benchmarkTab.progress.phases.load", { defaultValue: "Loading model into memory" }),
    dataset: runMode === "perplexity"
      ? t("benchmarkTab.progress.phases.datasetPerplexity", { defaultValue: "Loading the evaluation text" })
      : t("benchmarkTab.progress.phases.datasetAccuracy", { defaultValue: "Loading the questions" }),
    evaluating: runMode === "perplexity"
      ? t("benchmarkTab.progress.phases.evaluatingPerplexity", { defaultValue: "Scoring text samples" })
      : t("benchmarkTab.progress.phases.evaluatingAccuracy", { defaultValue: "Answering questions" }),
    generating: t("benchmarkTab.progress.phases.generating", { tokens: benchmarkDraft.maxTokens, defaultValue: "Generating up to {tokens} tokens" }),
    saving: t("benchmarkTab.progress.phases.saving", { defaultValue: "Saving the result" }),
  };
  const counted = countedItems(benchmarkProgress);
  const benchmarkProgressDetail =
    benchmarkProgress?.phase === "evaluating" && counted
      ? runMode === "perplexity"
        ? t("benchmarkTab.progress.detail.samples", { done: counted.done, total: counted.total, defaultValue: "{done} of {total} samples" })
        : t("benchmarkTab.progress.detail.questions", {
            done: counted.done,
            total: counted.total,
            correct: benchmarkProgress.detail?.correct ?? 0,
            defaultValue: "{done} of {total} questions, {correct} correct",
          })
      : benchmarkProgress?.phase === "generating"
        ? t("benchmarkTab.progress.detail.generating", { defaultValue: "running; the engine reports the token count when it finishes" })
        : benchmarkProgress?.phase === "loading" && benchmarkProgress.message
          ? benchmarkProgress.message
          : null;

  return (
    <div className="modal-overlay benchmark-result-modal">
      <div ref={dialogRef} className="modal-content" role="dialog" aria-modal="true" aria-labelledby={titleId} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 id={titleId}>
            {busyAction === "Running benchmark..."
              ? t("benchmarkTab.modal.titleRunning", { defaultValue: "Running benchmark" })
              : benchmarkCancelOutcome
                ? t("benchmarkTab.modal.titleCancelled", { defaultValue: "Benchmark cancelled" })
                : benchmarkError
                  ? t("benchmarkTab.modal.titleFailed", { defaultValue: "Benchmark failed" })
                  : t("benchmarkTab.modal.titleComplete", { defaultValue: "Benchmark complete" })}
          </h3>
        </div>
        <div className="modal-body">
          {busyAction === "Running benchmark..." && benchmarkStartedAt ? (
            <>
              <LiveProgress
                title={t("benchmarkTab.progress.title", { defaultValue: "Running benchmark" })}
                subtitle={modelName}
                startedAt={benchmarkStartedAt}
                accent="benchmark"
                measuredOnly
                realProgress={benchmarkProgress}
                activeDetail={benchmarkProgressDetail}
                phases={[
                  ...benchmarkPhaseIds(runMode).map((id) => ({ id, label: progressPhaseLabels[id] ?? id, estimatedSeconds: 0 })),
                ] as LiveProgressPhase[]}
              />
              <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 12 }}>
                <button
                  type="button"
                  className="secondary-button danger-button"
                  onClick={onCancelBenchmark}
                  disabled={benchmarkCancelling}
                >
                  {benchmarkCancelling
                    ? t("benchmarkTab.modal.cancelling", { defaultValue: "Stopping the run..." })
                    : t("benchmarkTab.modal.cancel", { defaultValue: "Cancel benchmark" })}
                </button>
              </div>
            </>
          ) : benchmarkCancelOutcome ? (
            <div className="callout quiet" role="status" data-testid="benchmark-cancelled">
              {benchmarkCancelOutcome.confirmed ? (
                <>
                  <p>{t("benchmarkTab.modal.cancelledNothingSaved", { defaultValue: "The run was stopped. Nothing was saved to the history." })}</p>
                  <p>
                    {benchmarkCancelOutcome.modelUnloaded
                      ? t("benchmarkTab.modal.cancelledModelUnloaded", { defaultValue: "The model was unloaded." })
                      : t("benchmarkTab.modal.cancelledModelKept", { defaultValue: "The model that was loaded before the run stays loaded." })}
                  </p>
                </>
              ) : (
                <p>{t("benchmarkTab.modal.cancelUnconfirmed", { defaultValue: "The app stopped waiting, but could not reach the backend to stop the run. It may still be running: check the Server page." })}</p>
              )}
            </div>
          ) : benchmarkError ? (
            <div className="callout error">
              <h3>{t("benchmarkTab.modal.titleFailed", { defaultValue: "Benchmark failed" })}</h3>
              <p>{benchmarkError}</p>
              <details className="debug-details">
                <summary>{t("benchmarkTab.modal.debugDetails", { defaultValue: "Debug details" })}</summary>
                <dl className="debug-grid">
                  <dt>{t("benchmarkTab.modal.model", { defaultValue: "Model" })}</dt>
                  <dd><code>{benchmarkDraft.modelRef || "\u2014"}</code></dd>
                  <dt>{t("benchmarkTab.modal.source", { defaultValue: "Source" })}</dt>
                  <dd><code>{benchmarkDraft.source || "\u2014"}</code></dd>
                  <dt>{t("benchmarkTab.modal.backend", { defaultValue: "Backend" })}</dt>
                  <dd>{benchmarkDraft.backend || "auto"}</dd>
                  <dt>{t("benchmarkTab.modal.path", { defaultValue: "Path" })}</dt>
                  <dd><code>{benchmarkDraft.path || "\u2014"}</code></dd>
                  <dt>{t("benchmarkTab.modal.profile", { defaultValue: "Profile" })}</dt>
                  <dd>{benchmarkDraft.cacheStrategy} {benchmarkDraft.cacheBits}-bit {"\u00B7"} fp16{"\u00D7"}{benchmarkDraft.fp16Layers} {"\u00B7"} ctx {benchmarkDraft.contextTokens} {"\u00B7"} {benchmarkDraft.maxTokens} tok</dd>
                  <dt>{t("benchmarkTab.promptPreset", { defaultValue: "Prompt preset" })}</dt>
                  <dd>{benchmarkPromptId}</dd>
                </dl>
                <p className="muted-text debug-hint">
                  {t("benchmarkTab.modal.tailHint", { defaultValue: "Run" })} <code>tail -100 $(ls -t $TMPDIR/chaosengine-backend-*.log | head -1)</code> {t("benchmarkTab.modal.terminalHint", { defaultValue: "in Terminal for full stderr." })}
                </p>
              </details>
            </div>
          ) : latestRunCard ? (
            <div className="benchmark-last-run-card">
              {latestRunCard}
            </div>
          ) : null}
        </div>
        {busyAction !== "Running benchmark..." ? (
          <div className="modal-footer">
            <button
              ref={focusOnMount}
              className="primary-button"
              type="button"
              onClick={() => onShowBenchmarkModalChange(false)}
            >
              {benchmarkError || benchmarkCancelOutcome
                ? t("benchmarkTab.modal.close", { defaultValue: "Close" })
                : t("benchmarkTab.modal.ok", { defaultValue: "OK" })}
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
