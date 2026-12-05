/** A cache strategy's install output, collapsed by default (launch settings). */
import { useTranslation } from "react-i18next";
import type { StrategyInstallLog } from "../types";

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
  const lines = log?.steps.length
    ? log.steps.map((step) => [
      `$ ${step.command}`,
      `[${step.status.toUpperCase()}] ${step.label}`,
      formatStrategyInstallOutput(step.output, step.status),
    ].join("\n")).join("\n\n")
    : t("installTerminal.noOutputYet", { defaultValue: "No install output yet. Run the installer to capture stdout and stderr here." });

  return (
    <details className={`strategy-install-terminal strategy-install-terminal--${status}`}>
      <summary className="strategy-install-terminal-summary">
        <span>{t("installTerminal.title", { label, defaultValue: "{label} install terminal" })}</span>
        <span className={`strategy-install-terminal-status strategy-install-terminal-status--${status}`}>
          {summaryStatus}
        </span>
      </summary>
      <div className="strategy-install-terminal-meta">
        {log?.startedAt
          ? <span>{t("installTerminal.startedAt", { time: log.startedAt, defaultValue: "Started {time}" })}</span>
          : <span>{t("installTerminal.collapsedHint", { defaultValue: "Collapsed by default. Open after an install attempt to inspect failures." })}</span>}
        {log?.finishedAt ? <span>{t("installTerminal.finishedAt", { time: log.finishedAt, defaultValue: "Finished {time}" })}</span> : null}
      </div>
      <pre className="strategy-install-terminal-output">{lines}</pre>
    </details>
  );
}

function formatStrategyInstallOutput(output: string, status: string): string {
  const trimmed = output.trim();
  if (!trimmed || status !== "success") return trimmed || "(no output)";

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
    filtered.push("[pip resolver warnings omitted; install command exited successfully]");
  }
  return filtered.join("\n").trim() || "(no output)";
}
