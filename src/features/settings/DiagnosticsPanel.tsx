import { VideoToolsRow } from "../videotools/VideoToolsRow";
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { fetchDiagnosticsSnapshot, type DiagnosticsSnapshot } from "../../api";
import { AcceleratorsBoostPack } from "./AcceleratorsBoostPack";
import { DiagnosticsRecoveryActions } from "./DiagnosticsRecoveryActions";
import { DiagnosticsHealth, DiagnosticsSnapshotView } from "./DiagnosticsSnapshotView";
import { formatSnapshotAsMarkdown } from "./diagnosticsMarkdown";
import { LlamaCudaPanel } from "./LlamaCudaPanel";
import { SdcppPanel } from "./SdcppPanel";
import type { SystemStats } from "../../types/system";
import { VllmPanel } from "./VllmPanel";
import { WslBridgePanel } from "./WslBridgePanel";
import "./diagnosticsChips.css";

// In-app troubleshooting panel. Surfaces OS, hardware, runtime paths,
// GPU state, env vars, and the backend log tail without asking users to
// run PowerShell commands. The Copy button formats everything as Markdown
// so users can paste a single block into a support thread.
//
// Design bias: observability first, actions sparingly. The read-only
// snapshot lives in DiagnosticsSnapshotView and the few recovery buttons
// in DiagnosticsRecoveryActions. Empty / missing values are rendered as
// "—" so users can distinguish "not applicable here" from "broken".
//
// Every label on screen goes through t() (diagnostics.json "panel").
// The copied markdown stays in English on purpose: it is read by
// support, not by the user.

export interface DiagnosticsPanelProps {
  backendOnline: boolean;
  /** Platform and architecture as the workspace reports them: the chips that used to sit in the page header (D0176). */
  hostSystem?: Pick<SystemStats, "platform" | "arch">;
  /** Cache strategy of the loaded model, or of the next launch. */
  cacheLabel?: string;
  onRestartServer: () => void;
  busyAction: string | null;
}

export function DiagnosticsPanel({ backendOnline, hostSystem, cacheLabel, onRestartServer, busyAction }: DiagnosticsPanelProps) {
  const { t } = useTranslation("diagnostics");
  const { t: tRuntime } = useTranslation("runtime");
  const [snapshot, setSnapshot] = useState<DiagnosticsSnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastFetchedAt, setLastFetchedAt] = useState<number | null>(null);
  const [copyStatus, setCopyStatus] = useState<"idle" | "copied" | "failed">("idle");

  const refresh = useCallback(async () => {
    if (!backendOnline) return;
    setLoading(true);
    setError(null);
    try {
      const next = await fetchDiagnosticsSnapshot();
      setSnapshot(next);
      setLastFetchedAt(Date.now());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [backendOnline]);

  useEffect(() => {
    // One-shot fetch when the panel first becomes reachable. Users can
    // hit Refresh to pull again; we deliberately don't auto-poll so the
    // torch probe subprocess doesn't fire every second.
    if (backendOnline && snapshot === null && !loading) {
      void refresh();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline]);

  async function handleCopy() {
    if (!snapshot) return;
    const markdown = formatSnapshotAsMarkdown(snapshot);
    try {
      await navigator.clipboard.writeText(markdown);
      setCopyStatus("copied");
      window.setTimeout(() => setCopyStatus("idle"), 2500);
    } catch {
      setCopyStatus("failed");
      window.setTimeout(() => setCopyStatus("idle"), 2500);
    }
  }

  const copyLabel = copyStatus === "copied"
    ? t("panel.copied", { defaultValue: "Copied!" })
    : copyStatus === "failed"
      ? t("panel.copyFailed", { defaultValue: "Copy failed" })
      : t("panel.copy", { defaultValue: "Copy diagnostics" });

  return (
    <Panel
      className="panel-scroll"
      title={t("title", { defaultValue: "Diagnostics" })}
      subtitle={t("subtitleSnapshot", {
        defaultValue: "System snapshot for troubleshooting. Copy-paste the markdown to share with support when something misbehaves.",
      })}
      actions={
        <div className="button-row">
          <button
            className="secondary-button"
            type="button"
            onClick={() => void refresh()}
            disabled={!backendOnline || loading}
          >
            {loading
              ? t("panel.refreshing", { defaultValue: "Refreshing..." })
              : t("panel.refresh", { defaultValue: "Refresh" })}
          </button>
          <button
            className="primary-button"
            type="button"
            onClick={() => void handleCopy()}
            disabled={!snapshot}
          >
            {copyLabel}
          </button>
        </div>
      }
    >
      <PlatformChips
        chips={[
          { id: "platform", label: t("panel.rows.system", { defaultValue: "System" }), value: hostSystem?.platform },
          { id: "arch", label: t("panel.rows.machine", { defaultValue: "Machine" }), value: hostSystem?.arch },
          { id: "cache", label: tRuntime("controls.cacheStrategy", { defaultValue: "Cache strategy" }), value: cacheLabel, accent: true },
        ]}
      />

      {error ? (
        <p className="muted-text" style={{ color: "var(--red-2)" }}>
          {t("panel.fetchError", { defaultValue: "Could not fetch diagnostics: {error}", error })}
        </p>
      ) : null}

      {!snapshot && loading ? (
        <p className="muted-text">{t("panel.gathering", { defaultValue: "Gathering system info..." })}</p>
      ) : null}

      {!snapshot && !loading && !error ? (
        <p className="muted-text">
          {backendOnline
            ? t("panel.clickRefresh", { defaultValue: "Click Refresh to fetch diagnostics." })
            : t("panel.backendOffline", { defaultValue: "The backend is not answering. The snapshot fills in when it is back." })}
        </p>
      ) : null}

      {snapshot ? (
        // SHELL-2: the health line and the ways out first; the raw tables and the log fold under Details.
        <div className="diagnostics-body">
          <DiagnosticsHealth snapshot={snapshot} />
          <DiagnosticsRecoveryActions
            os={snapshot.os}
            nvidia={snapshot.hardware.gpu?.nvidiaSmiOnPath !== false}
            backendOnline={backendOnline}
            onRestartServer={onRestartServer}
            busyAction={busyAction}
            onRefresh={refresh}
          />
          <DiagnosticsSnapshotView snapshot={snapshot} lastFetchedAt={lastFetchedAt} />
        </div>
      ) : null}
    </Panel>
  );
}

/** Platform, architecture and cache strategy as labelled chips; a value the workspace has not reported is left out. */
function PlatformChips({ chips }: { chips: Array<{ id: string; label: string; value?: string; accent?: boolean }> }) {
  const known = chips.filter((chip) => chip.value);
  if (known.length === 0) return null;
  return (
    <dl className="diagnostics-chips">
      {known.map((chip) => (
        <div key={chip.id} className="diagnostics-chips__item" data-chip={chip.id}>
          <dt className="eyebrow">{chip.label}</dt>
          <dd className={`badge ${chip.accent ? "accent" : "muted"}`}>{chip.value}</dd>
        </div>
      ))}
    </dl>
  );
}

// Settings > Accelerators. The Boost Pack and the WSL bridge used to sit at
// the bottom of the Diagnostics panel, below the system snapshot; refreshing
// the snapshot grew that panel and pushed them off screen with no way to scroll
// to them, so they now have their own tab.
export function AcceleratorsPanel({
  backendOnline,
  hostSystem,
}: {
  backendOnline: boolean;
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
}) {
  const { t } = useTranslation("diagnostics");
  return (
    <Panel
      className="panel-scroll"
      title={t("accelerators.title", { defaultValue: "Accelerators" })}
      subtitle={
        // SHELL-22: the WSL bridge is named only where it exists.
        hostSystem?.platform === "Windows"
          ? t("accelerators.subtitleWindows", {
            defaultValue: "Optional speed-ups for image, video and chat inference, and the WSL bridge.",
          })
          : t("accelerators.subtitle", { defaultValue: "Optional speed-ups for image, video and chat inference." })
      }
    >
      <VideoToolsRow backendOnline={backendOnline} />
      <SdcppPanel backendOnline={backendOnline} />
      <AcceleratorsBoostPack backendOnline={backendOnline} hostSystem={hostSystem} />
      <LlamaCudaPanel backendOnline={backendOnline} />
      <VllmPanel backendOnline={backendOnline} />
      <WslBridgePanel backendOnline={backendOnline} />
    </Panel>
  );
}

export { DiskUsagePanel } from "./DiskUsagePanel";
