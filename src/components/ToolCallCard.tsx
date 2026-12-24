import { useState } from "react";
import i18next from "i18next";
import { useTranslation } from "react-i18next";
import type { JobProgress, ToolCallInfo, ToolRenderAs } from "../types";
import { formatClock, formatDuration, formatFullTime, isValidTime, liveElapsedSeconds, useNow } from "../utils/chatTime";
import { CodeBlock } from "./CodeBlock";
import { JobProgressLine } from "./JobProgressLine";
import { RichMarkdown } from "./RichMarkdown";

interface ToolCallCardProps {
  /** `polls` is set when several waits on one job were merged into this card. */
  toolCall: ToolCallInfo & { polls?: number };
}

/**
 * Phase 2.8: switch on the tool's `renderAs` hint and render the
 * structured payload natively. Falls back to the legacy plain-text
 * pre block for tools that don't opt in or that explicitly send
 * `renderAs: "json"`.
 */
function renderStructuredOutput(toolCall: ToolCallInfo): React.ReactNode {
  const renderAs: ToolRenderAs = (toolCall.renderAs as ToolRenderAs | null | undefined) ?? "json";
  const data = toolCall.data ?? {};

  if (renderAs === "table" && Array.isArray(data.rows)) {
    const columns = Array.isArray(data.columns) ? (data.columns as string[]) : null;
    const rows = data.rows as unknown[][];
    return (
      <div className="tool-output-table">
        {typeof data.title === "string" ? (
          <div className="tool-output-table__title">{data.title as string}</div>
        ) : null}
        <table>
          {columns ? (
            <thead>
              <tr>
                {columns.map((col, i) => (
                  <th key={i}>{col}</th>
                ))}
              </tr>
            </thead>
          ) : null}
          <tbody>
            {rows.map((row, ri) => (
              <tr key={ri}>
                {row.map((cell, ci) => {
                  const text = typeof cell === "string" ? cell : JSON.stringify(cell);
                  // Render URL columns as clickable links.
                  if (typeof cell === "string" && /^https?:\/\//.test(cell)) {
                    return (
                      <td key={ci}>
                        <a href={cell} target="_blank" rel="noreferrer noopener">{cell}</a>
                      </td>
                    );
                  }
                  return <td key={ci}>{text}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  if (renderAs === "code" && typeof data.code === "string") {
    return (
      <CodeBlock code={data.code as string} language={(data.language as string) ?? "text"} />
    );
  }

  if (renderAs === "markdown" && typeof data.markdown === "string") {
    return (
      <div className="markdown-content tool-output-markdown">
        <RichMarkdown>{data.markdown as string}</RichMarkdown>
      </div>
    );
  }

  if (renderAs === "image" && typeof data.src === "string") {
    return (
      <img
        src={data.src as string}
        alt={typeof data.alt === "string" ? (data.alt as string) : i18next.t("chat:toolCall.outputAlt", { defaultValue: "tool output" })}
        className="tool-output-image"
      />
    );
  }

  // Fallback: legacy plain-text pre block.
  return (
    <pre
      style={{
        background: "var(--app-bg)",
        borderRadius: 6,
        padding: 8,
        margin: 0,
        color: "var(--ink-soft)",
        whiteSpace: "pre-wrap",
        wordBreak: "break-word",
        maxHeight: 200,
        overflow: "auto",
      }}
    >
      {toolCall.result}
    </pre>
  );
}

const TOOL_ICONS: Record<string, string> = {
  web_search: "web", // the badge shows four letters at most: "search" read "SEAR"
  calculator: "calc",
  code_executor: "code",
  file_reader: "file",
};

export function ToolCallCard({ toolCall }: ToolCallCardProps) {
  const [expanded, setExpanded] = useState(false);
  const { t, i18n } = useTranslation("chat");
  const locale = i18n.language;
  const running = Boolean(toolCall.running);
  const now = useNow(running);
  const elapsed = liveElapsedSeconds(toolCall, now);
  // "started 07:31 · 4 min 12 sec" (ticking while it runs). Calls saved before start times existed show their elapsed time only.
  const timing = isValidTime(toolCall.startedAt)
    ? [
        t("toolCall.startedAt", { time: formatClock(toolCall.startedAt, locale), defaultValue: "started {time}" }),
        elapsed !== null ? formatDuration(elapsed, locale) : null,
        toolCall.polls && toolCall.polls > 1 ? t("toolCall.polls", { count: toolCall.polls, defaultValue: "{count} checks" }) : null,
      ].filter(Boolean).join(" \u00b7 ")
    : `${toolCall.elapsed.toFixed(1)}s`;
  const liveProgress = running ? ((toolCall.data?.progress as JobProgress | undefined) ?? null) : null;

  const icon = TOOL_ICONS[toolCall.name] ?? "tool";
  // FU-039 (2026-05-10): defensive guards on every shape field that
  // ``Object.entries`` / ``string.slice`` / ``JSON.stringify`` would
  // throw on. Root cause was a Coder-Next + Tools turn whose backend
  // ``tool_calls[]`` shape arrived with ``arguments: null`` (the
  // upstream model emitted no parseable JSON arguments and the agent
  // loop forwarded ``None`` rather than ``{}``). Once that null
  // landed in the persisted session, every re-render of the affected
  // turn re-crashed the Chat tab — the user could not even read past
  // history until the session was nuked from localStorage. Default to
  // an empty record so the card renders an ``args: (none)`` summary
  // instead of blanking the tab. The agent-side fix to never emit
  // null is the right long-term answer (FU-040 follow-up), but this
  // boundary keeps the UI usable for old records too.
  const safeArgs: Record<string, unknown> =
    toolCall.arguments && typeof toolCall.arguments === "object"
      ? (toolCall.arguments as Record<string, unknown>)
      : {};
  const argEntries = Object.entries(safeArgs);
  const argSummary = argEntries.length === 0
    ? t("toolCall.noArguments", { defaultValue: "(no arguments)" })
    : argEntries
        .map(([k, v]) => {
          const str = typeof v === "string" ? v : JSON.stringify(v);
          return `${k}: ${str.length > 60 ? str.slice(0, 60) + "..." : str}`;
        })
        .join(", ");

  return (
    <div
      style={{
        margin: "8px 0",
        border: "1px solid var(--border)",
        borderRadius: 8,
        background: "var(--card-alt)",
        overflow: "hidden",
      }}
    >
      <button
        type="button"
        onClick={() => setExpanded(!expanded)}
        style={{
          display: "flex",
          alignItems: "center",
          gap: 8,
          width: "100%",
          padding: "8px 12px",
          border: "none",
          background: "transparent",
          color: "var(--ink-soft)",
          cursor: "pointer",
          textAlign: "left",
          fontSize: 13,
        }}
      >
        <span
          style={{
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            width: 24,
            height: 24,
            borderRadius: 6,
            background: "var(--chip-bg)",
            color: "var(--accent)",
            fontSize: 10,
            fontWeight: 700,
            textTransform: "uppercase",
            flexShrink: 0,
          }}
        >
          {icon.slice(0, 4)}
        </span>
        <span style={{ fontWeight: 600, color: "var(--accent)" }}>{toolCall.name}</span>
        <span style={{ color: "var(--ink-dim)", flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          {argSummary}
        </span>
        <span
          style={{ color: "var(--ink-faint)", fontSize: 11, flexShrink: 0 }}
          title={isValidTime(toolCall.startedAt) ? formatFullTime(toolCall.startedAt, locale) : undefined}
          data-testid="tool-call-timing"
        >
          {timing}
        </span>
        <span style={{ color: "var(--ink-faint)", fontSize: 14, flexShrink: 0 }}>
          {expanded ? "\u25B2" : "\u25BC"}
        </span>
      </button>

      {liveProgress ? (
        <div style={{ padding: "0 12px 8px" }}>
          <JobProgressLine progress={liveProgress} running />
        </div>
      ) : null}

      {expanded && (
        <div style={{ padding: "0 12px 12px", fontSize: 12 }}>
          <div style={{ marginBottom: 8 }}>
            <div style={{ color: "var(--ink-dim)", marginBottom: 4, fontWeight: 600 }}>
              {t("toolCall.input", { defaultValue: "Input" })}
            </div>
            <pre
              style={{
                background: "var(--app-bg)",
                borderRadius: 6,
                padding: 8,
                margin: 0,
                color: "var(--ink-soft)",
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
                maxHeight: 120,
                overflow: "auto",
              }}
            >
              {JSON.stringify(toolCall.arguments, null, 2)}
            </pre>
          </div>
          <div>
            <div style={{ color: "var(--ink-dim)", marginBottom: 4, fontWeight: 600 }}>
              {t("toolCall.result", { defaultValue: "Result" })}
            </div>
            {renderStructuredOutput(toolCall)}
          </div>
        </div>
      )}
    </div>
  );
}
