import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { CitationInfo } from "../types";

interface CitationBadgeProps {
  citations: CitationInfo[];
}

export function CitationBadge({ citations }: CitationBadgeProps) {
  const { t } = useTranslation("chat");
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);

  if (!citations.length) return null;

  return (
    <div style={{ margin: "6px 0 2px", display: "flex", flexWrap: "wrap", gap: 4, alignItems: "flex-start" }}>
      <span style={{ color: "var(--ink-faint)", fontSize: 11, lineHeight: "22px" }}>{t("citations.sourcesLabel", { defaultValue: "Sources:" })}</span>
      {citations.map((c, i) => (
        <span key={`${c.docId}-${c.chunkIndex}`} style={{ position: "relative" }}>
          <button
            type="button"
            onClick={() => setExpandedIndex(expandedIndex === i ? null : i)}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              padding: "2px 8px",
              borderRadius: 4,
              border: "1px solid var(--border)",
              background: expandedIndex === i ? "var(--info-bg)" : "var(--card-alt)",
              color: "var(--accent)",
              cursor: "pointer",
              fontSize: 11,
              fontWeight: 600,
            }}
          >
            [{i + 1}] {c.docName}
          </button>
          {expandedIndex === i && (
            <div
              style={{
                position: "absolute",
                top: "100%",
                left: 0,
                zIndex: 20,
                marginTop: 4,
                padding: 10,
                borderRadius: 8,
                border: "1px solid var(--border)",
                background: "var(--panel)",
                boxShadow: "0 4px 12px rgba(0, 0, 0, calc(0.4 * var(--shadow-k)))",
                width: 320,
                maxHeight: 200,
                overflow: "auto",
                fontSize: 12,
                color: "var(--ink-soft)",
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--accent)" }}>
                {c.docName} {c.page != null
                  ? t("citations.pageInfo", { page: c.page, defaultValue: `(page ${c.page})` })
                  : ""} - {t("citations.chunkLabel", { index: c.chunkIndex + 1, defaultValue: `Chunk ${c.chunkIndex + 1}` })}
              </div>
              <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.5, color: "var(--muted)" }}>
                {c.preview}
              </div>
            </div>
          )}
        </span>
      ))}
    </div>
  );
}
