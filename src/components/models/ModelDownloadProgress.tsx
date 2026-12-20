import { useRef } from "react";
import { useTranslation } from "react-i18next";
import {
  type DownloadSample,
  downloadProgressLabel,
  downloadProgressPercent,
  downloadRate,
  downloadSizeTooltip,
  knownDownloadTotalGb,
  number,
} from "../../utils";
import { formatDuration } from "../../utils/chatTime";
import type { ResolvedModelStatus } from "./modelStatus";

/**
 * The progress line under a row that is downloading or paused: bar, percent label and "downloaded / total GB".
 * Reads the same `DownloadStatus` the status icon tooltip reads, so every Models page shows it alike.
 */
export function ModelDownloadProgress({ status }: { status: ResolvedModelStatus }) {
  const { t, i18n } = useTranslation("library");
  // Size readings as the rows poll, for the speed and the time left.
  const samples = useRef<DownloadSample[]>([]);
  const downloadedGb = status.download?.downloadedGb ?? 0;
  const lastSample = samples.current[samples.current.length - 1];
  const atMs = Date.now();
  if (status.state !== "downloading") {
    samples.current = [];
  } else if (!lastSample || lastSample.downloadedGb !== downloadedGb) {
    samples.current = [...samples.current.filter((sample) => atMs - sample.atMs <= 30_000), { atMs, downloadedGb }];
  }
  if (status.state !== "downloading" && status.state !== "paused") return null;
  const download = status.download;
  const paused = status.state === "paused";
  const percent = downloadProgressPercent(download);
  const label = downloadProgressLabel(download ?? (paused ? { repo: "", state: "cancelled", progress: 0, downloadedGb: 0, totalGb: null, error: null } : null));
  const size = downloadSizeTooltip(download);
  const rate = paused ? null : downloadRate(samples.current, knownDownloadTotalGb(download), atMs);
  const rateLine = rate
    ? rate.secondsLeft !== null
      ? t("download.speedLeft", {
          speed: number(rate.mbPerSecond, rate.mbPerSecond < 10 ? 1 : 0),
          time: formatDuration(rate.secondsLeft, i18n.language),
          defaultValue: "{speed} MB/s, about {time} left",
        })
      : t("download.speed", { speed: number(rate.mbPerSecond, rate.mbPerSecond < 10 ? 1 : 0), defaultValue: "{speed} MB/s" })
    : null;
  return (
    <div className={`models-card__progress${paused ? " is-paused" : ""}`} data-testid="model-download-progress">
      <div
        className={`progress-track models-card__progress-track${percent === null && !paused ? " is-indeterminate" : ""}`}
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent ?? undefined}
      >
        <div className="progress-fill" style={{ width: `${percent ?? (paused ? 0 : 100)}%` }} />
      </div>
      <div className="models-card__progress-meta">
        <span>{label}</span>
        {size ? <span className="muted-text">{size}</span> : null}
        {rateLine ? <span className="muted-text">{rateLine}</span> : null}
      </div>
    </div>
  );
}
