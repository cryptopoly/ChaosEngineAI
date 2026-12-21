import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { StatusIcon, type ModelStatusKind } from "../ModelActionIcons";
import { downloadProgressLabel, downloadSizeTooltip } from "../../utils";
import type { ResolvedModelStatus } from "./modelStatus";
import type { ModelStatusBucket } from "./modelEntry";

export function modelStatusLabel(status: ResolvedModelStatus, t: TFunction<"library">): string {
  if (status.loaded) return t("models.status.loaded", { defaultValue: "Loaded in memory" });
  switch (status.state) {
    case "installed":
      return t("models.status.installed", { defaultValue: "Installed" });
    case "downloading":
      return t("models.status.downloading", { defaultValue: "Downloading" });
    case "paused":
      return t("models.status.paused", { defaultValue: "Paused" });
    case "failed":
      return t("models.status.failed", { defaultValue: "Failed" });
    case "broken":
      return t("models.status.broken", { defaultValue: "Broken" });
    case "partial":
      return t("models.status.partial", { defaultValue: "Incomplete" });
    default:
      return t("models.status.available", { defaultValue: "Not installed" });
  }
}

export function modelBucketLabel(bucket: ModelStatusBucket | "all", t: TFunction<"library">): string {
  switch (bucket) {
    case "installed":
      return t("models.availability.installed", { defaultValue: "Installed" });
    case "available":
      return t("models.availability.available", { defaultValue: "Available" });
    case "downloading":
      return t("models.availability.downloading", { defaultValue: "Downloading" });
    case "attention":
      return t("models.availability.attention", { defaultValue: "Needs attention" });
    default:
      return t("models.availability.all", { defaultValue: "All" });
  }
}

/** Progress / error detail shown in the chip's tooltip. */
export function modelStatusDetail(status: ResolvedModelStatus, t: TFunction<"library">, reason?: string | null): string | null {
  const download = status.download;
  if (status.state === "downloading" || status.state === "paused") {
    if (!download) return null;
    return [downloadProgressLabel(download), downloadSizeTooltip(download)].filter(Boolean).join(" / ") || null;
  }
  if (status.state === "failed") {
    return download?.error ?? t("models.status.failedDetail", { defaultValue: "Download failed" });
  }
  if (status.state === "broken") return reason ?? null;
  return null;
}

/**
 * The one status chip of every Models page (CHAT-7, MEDIA-5, MEDIA-6): an icon and a word in the same pill, coloured
 * only for a state worth a look (installed, loaded, downloading, paused, incomplete, failed, a licence to accept).
 * A model that is simply not installed is the normal state: plain muted words, no pill and no warning colour, since the
 * Download button beside it says the same. Under 900 px the pills show their icon only and the plain words go.
 */
export function ModelStatusPill({ kind, label, detail }: { kind: ModelStatusKind; label: string; detail?: string | null }) {
  return <StatusIcon status={kind} label={label} detail={detail} showLabel />;
}

/** "Not installed" and the like: muted words, no pill. */
export function ModelStatusQuiet({ label }: { label: string }) {
  return <span className="model-status-quiet">{label}</span>;
}

export function ModelStatusChip({ status, reason }: { status: ResolvedModelStatus; reason?: string | null }) {
  const { t } = useTranslation("library");
  const label = modelStatusLabel(status, t);
  if (status.state === "available") return <ModelStatusQuiet label={label} />;
  return <ModelStatusPill kind={status.chip} label={label} detail={modelStatusDetail(status, t, reason)} />;
}
