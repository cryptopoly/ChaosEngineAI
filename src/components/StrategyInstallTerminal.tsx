/** A cache strategy's install output, collapsed by default (launch settings). */
import i18next from "i18next";
import { useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import type { StrategyInstallLog, StrategyInstallLogStep } from "../types";
import { cancelSystemInstall } from "../api";

/** Install steps that run as a background system install, which Cancel can stop (B1442). */
const CANCELLABLE_SYSTEM_INSTALLS = new Set(["llama-server-turbo"]);

export function StrategyInstallTerminal({
  label,
  log,
}: {
  label: string;
  log?: StrategyInstallLog;
}) {
  const { t } = useTranslation("runtime");
  const status = log?.status ?? "idle";
  const summaryStatus =
    status === "running" ? t("installTerminal.statusRunning", { defaultValue: "running" }) :
    status === "success" ? t("installTerminal.statusComplete", { defaultValue: "complete" }) :
    status === "failed" ? t("installTerminal.statusFailed", { defaultValue: "failed" }) :
    t("installTerminal.statusReady", { defaultValue: "ready" });
  // The running step's elapsed time and current step also go in the summary line, which stays in view while the
  // output below follows the newest lines.
  const runningStep = log?.steps.find((step) => step.status === "running");
  const cancellable = status === "running" && runningStep != null && CANCELLABLE_SYSTEM_INSTALLS.has(runningStep.id);
  const [cancelling, setCancelling] = useState(false);
  const cancel = () => {
    if (!runningStep) return;
    setCancelling(true);
    // The install's own poll sees the job end and closes the log; a failed ask leaves the button to try again.
    void cancelSystemInstall(runningStep.id).catch(() => setCancelling(false));
  };
  const outputRef = useRef<HTMLPreElement>(null);
  const lines = log?.steps.length
    ? log.steps.map((step) => [
      `$ ${step.command}`,
      `[${step.status.toUpperCase()}] ${step.label}${stepProgress(step, t)}`,
      step.status === "running" && !step.output.trim()
        ? t("installTerminal.waitingForOutput", { defaultValue: "(waiting for output)" })
        : formatStrategyInstallOutput(step.output, step.status),
    ].join("\n")).join("\n\n")
    : t("installTerminal.noOutputYet", { defaultValue: "No install output yet. Run the installer to capture stdout and stderr here." });

  // Follow the output while it grows, unless the reader has scrolled up to look at something.
  const followRef = useRef(true);
  useLayoutEffect(() => {
    const pre = outputRef.current;
    if (pre && followRef.current) pre.scrollTop = pre.scrollHeight;
  }, [lines]);

  return (
    <details className={`strategy-install-terminal strategy-install-terminal--${status}`}>
      <summary className="strategy-install-terminal-summary">
        <span>{t("installTerminal.title", { label, defaultValue: "{label} install terminal" })}</span>
        {runningStep?.progress ? (
          <span className="strategy-install-terminal-progress">{stepProgress(runningStep, t).replace(/^ · /, "")}</span>
        ) : null}
        <span className={`strategy-install-terminal-status strategy-install-terminal-status--${status}`}>
          {summaryStatus}
        </span>
      </summary>
      <div className="strategy-install-terminal-meta">
        {log?.startedAt
          ? <span>{t("installTerminal.startedAt", { time: log.startedAt, defaultValue: "Started {time}" })}</span>
          : <span>{t("installTerminal.collapsedHint", { defaultValue: "Collapsed by default. Open after an install attempt to inspect failures." })}</span>}
        {log?.finishedAt ? <span>{t("installTerminal.finishedAt", { time: log.finishedAt, defaultValue: "Finished {time}" })}</span> : null}
        {cancellable ? (
          <button type="button" className="secondary-button small-button" disabled={cancelling} onClick={cancel}>
            {cancelling
              ? t("installTerminal.cancelling", { defaultValue: "Cancelling..." })
              : t("installTerminal.cancel", { defaultValue: "Cancel" })}
          </button>
        ) : null}
      </div>
      <pre
        ref={outputRef}
        className="strategy-install-terminal-output"
        onScroll={(event) => {
          const pre = event.currentTarget;
          followRef.current = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;
        }}
      >
        {lines}
      </pre>
    </details>
  );
}

/** " · 3m 05s · Cloning the fork" while a background install runs. */
export function formatElapsed(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function stepProgress(step: StrategyInstallLogStep, t: TFunction<"runtime">): string {
  if (step.status !== "running" || !step.progress) return "";
  const parts = [formatElapsed(step.progress.elapsedSeconds)];
  if (step.progress.step) {
    parts.push(t("installTerminal.currentStep", { step: step.progress.step, defaultValue: "now: {step}" }));
  }
  return ` · ${parts.join(" · ")}`;
}

export function formatStrategyInstallOutput(output: string, status: string): string {
  const trimmed = output.trim();
  if (!trimmed || status !== "success") return trimmed || i18next.t("runtime:installTerminal.noOutput", { defaultValue: "(no output)" });

  const lines = trimmed.split(/\r?\n/);
  const filtered: string[] = [];
  let omittedResolverWarning = false;
  let inResolverWarning = false;
  for (const line of lines) {
    const text = line.trim();
    if (/^ERROR: pip's dependency resolver does not currently take into account/i.test(text)) {
      omittedResolverWarning = true;
      inResolverWarning = true;
      continue;
    }
    if (inResolverWarning) {
      if (
        text === "" ||
        /^\S+\s+\S+\s+requires\s+.+which is not installed\.$/i.test(text) ||
        /^\S+\s+\S+\s+requires\s+.+but you have .+ which is incompatible\.$/i.test(text)
      ) {
        continue;
      }
      inResolverWarning = false;
    }
    filtered.push(line);
  }
  if (omittedResolverWarning) {
    filtered.push(i18next.t("runtime:installTerminal.resolverOmitted", { defaultValue: "[pip resolver warnings omitted; install command exited successfully]" }));
  }
  return filtered.join("\n").trim() || i18next.t("runtime:installTerminal.noOutput", { defaultValue: "(no output)" });
}
