import i18next from "i18next";
import type { DownloadStatus } from "../api";
import { number } from "./format";

export function buildDownloadStatusMap(statuses: DownloadStatus[]): Record<string, DownloadStatus> {
  return Object.fromEntries(statuses.map((status) => [status.repo, status]));
}

/** Whether a download fetches another file of the repo than ``file``, the one this row runs from: not this row's then. */
export function isOtherFile(download: DownloadStatus | null | undefined, file: string | null | undefined): boolean {
  return Boolean(download?.file && file && download.file !== file);
}

export function pendingDownloadStatus(repo: string, existing?: DownloadStatus | null): DownloadStatus {
  return {
    repo,
    state: "downloading",
    progress: Math.max(0, existing?.progress ?? 0),
    downloadedGb: Math.max(0, existing?.downloadedGb ?? 0),
    totalGb: typeof existing?.totalGb === "number" ? existing.totalGb : null,
    error: null,
  };
}

export function failedDownloadStatus(repo: string, error: string): DownloadStatus {
  return {
    repo,
    state: "failed",
    progress: 0,
    downloadedGb: 0,
    totalGb: null,
    error,
  };
}

/**
 * The total size to show, or `null` when it is not real: missing, zero, one that reads as 0.0 GB, or smaller than
 * what has already arrived (a wrong total). With `null` only what is known is shown (the bytes so far).
 */
export function knownDownloadTotalGb(download?: DownloadStatus | null): number | null {
  if (!download) return null;
  const totalGb = typeof download.totalGb === "number" && Number.isFinite(download.totalGb) ? download.totalGb : 0;
  if (totalGb < 0.05) return null;
  const downloadedGb = Math.max(0, download.downloadedGb ?? 0);
  if (downloadedGb > totalGb * 1.05 && download.state !== "completed") return null;
  return totalGb;
}

export function downloadProgressLabel(download?: DownloadStatus | null): string {
  const preparing = () => i18next.t("library:download.preparing", { defaultValue: "Preparing download..." });
  const pausedLabel = () => i18next.t("library:download.paused", { defaultValue: "Paused" });
  if (!download) return preparing();
  const paused = download.state === "cancelled";
  if (!paused && download.state !== "downloading") return "";
  if (!paused && download.retrying) return i18next.t("library:download.retrying", { defaultValue: "Connection lost, trying again" });
  const totalGb = knownDownloadTotalGb(download);
  const downloadedGb = Math.max(0, download.downloadedGb ?? 0);
  if (downloadedGb <= 0 && (download.progress ?? 0) <= 0) {
    return paused ? pausedLabel() : preparing();
  }
  if (totalGb !== null) {
    const pct = Math.max(downloadedGb > 0 ? 1 : 0, Math.round((download.progress ?? 0) * 100));
    return paused
      ? i18next.t("library:download.pausedPercent", { percent: pct, defaultValue: "Paused {percent}%" })
      : i18next.t("library:download.downloadingPercent", { percent: pct, defaultValue: "Downloading {percent}%" });
  }
  if (downloadedGb > 0) {
    return paused
      ? i18next.t("library:download.pausedAtSize", { size: number(downloadedGb), defaultValue: "Paused at {size} GB" })
      : i18next.t("library:download.downloadingSize", { size: number(downloadedGb), defaultValue: "Downloading {size} GB" });
  }
  return paused ? pausedLabel() : preparing();
}

export function downloadSizeTooltip(download?: DownloadStatus | null): string {
  if (!download) return "";
  const downloadedGb = Math.max(0, download.downloadedGb ?? 0);
  const totalGb = knownDownloadTotalGb(download);
  if (totalGb !== null && downloadedGb > 0) return `${number(downloadedGb)} / ${number(totalGb)} GB`;
  if (totalGb !== null) return i18next.t("library:download.sizeTotalGb", { size: number(totalGb), defaultValue: "{size} GB total" });
  if (downloadedGb > 0) return i18next.t("library:download.sizeDownloadedGb", { size: number(downloadedGb), defaultValue: "{size} GB downloaded" });
  return "";
}

/** The row progress bar: a filled share (0 to 100) when the total size is known, else `null` (an indeterminate bar). */
export function downloadProgressPercent(download?: DownloadStatus | null): number | null {
  if (!download) return null;
  const totalGb = knownDownloadTotalGb(download);
  if (totalGb === null) return null;
  const downloadedGb = Math.max(0, download.downloadedGb ?? 0);
  const raw = Number.isFinite(download.progress) ? download.progress : downloadedGb / totalGb;
  const pct = Math.round(Math.min(1, Math.max(0, raw)) * 100);
  if (download.state === "completed") return 100;
  // A started download shows at least 1 %; only a finished one shows 100 %.
  return Math.min(99, Math.max(downloadedGb > 0 ? 1 : 0, pct));
}

/** One reading of a download's size, for its speed. */
export interface DownloadSample {
  atMs: number;
  downloadedGb: number;
}

/**
 * Speed (MB/s) and seconds left from recent size readings: the change over the 20 s before `nowMs`, once at least
 * 3 s of readings are in. Null while too little is known, or when nothing moved in the last 20 s (paused, stalled).
 */
export function downloadRate(
  samples: DownloadSample[],
  totalGb: number | null,
  nowMs?: number,
): { mbPerSecond: number; secondsLeft: number | null } | null {
  if (samples.length < 2) return null;
  const last = samples[samples.length - 1];
  const now = Math.max(nowMs ?? last.atMs, last.atMs);
  if (now - last.atMs > 20_000) return null;
  const window = samples.filter((sample) => now - sample.atMs <= 20_000);
  const first = window[0];
  const seconds = (now - first.atMs) / 1000;
  const gb = last.downloadedGb - first.downloadedGb;
  if (seconds < 3 || gb <= 0) return null;
  const gbPerSecond = gb / seconds;
  const left = totalGb !== null ? Math.max(0, totalGb - last.downloadedGb) / gbPerSecond : null;
  return { mbPerSecond: gbPerSecond * 1024, secondsLeft: left };
}
