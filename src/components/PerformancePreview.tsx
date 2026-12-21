import { useTranslation } from "react-i18next";
import type { PreviewMetrics } from "../types";
import { MemoryBar } from "./MemoryBar";
import { cardSplitFor } from "./MoeOffloadField";
import { ProgressRow } from "./ProgressRow";
import { CHAT_RUNTIME_SHARE, getCacheFitStatus, usableCardGb } from "../utils/cache";
import { measuredSettingsParts, measuredSpeedState, offloadWarning } from "./performancePreviewNotes";
import type { TFunction } from "i18next";
import "./performancePreview.css";

interface PerformancePreviewProps {
  preview: PreviewMetrics;
  availableMemoryGb: number;
  totalMemoryGb: number;
  /** Discrete GPU VRAM in GB (CUDA card on Windows / Linux). When set,
   * the cache-fit check uses this as the binding constraint -- llama.cpp
   * places the KV cache on GPU with full offload, so a 60 GB cache on a
   * 24 GB 4090 fails on VRAM long before it would have failed on system
   * RAM. Null on Apple Silicon (unified memory already in
   * totalMemoryGb) or hosts with no detected discrete GPU. */
  gpuVramTotalGb?: number | null;
  compact?: boolean;
  actualDiskSizeGb?: number;
  /** Cache the engine really holds when it is more than the standard estimate (TensorFold keeps its own caches).
   * Drives the fit verdict and the memory bar, so "Fits easily" is never shown for a launch that will not fit. */
  fitCacheGb?: number;
  /** Blocks whose experts stay in system RAM for a mixture-of-experts GGUF on an NVIDIA card; null or omitted is
   * Automatic. The memory bar then shows the part on the card, not the whole file. */
  moeCpuLayers?: number | null;
  /** The Fit in memory launch setting (default on): with it on, llama.cpp moves experts a picked count leaves over. */
  fitEnabled?: boolean;
}

function fmt(value: number, digits = 1): string {
  return value.toFixed(digits);
}

function getSpeedLabel(tokS: number, t: TFunction): { label: string; className: string } | null {
  if (tokS < 5) return { label: t("performancePreview.speedSlow", { defaultValue: "Slow" }), className: "perf-preview__speed-label--slow" };
  if (tokS < 15) return { label: t("performancePreview.speedGood", { defaultValue: "Good" }), className: "perf-preview__speed-label--good" };
  if (tokS < 30) return { label: t("performancePreview.speedFast", { defaultValue: "Fast" }), className: "perf-preview__speed-label--fast" };
  return { label: t("performancePreview.speedVeryFast", { defaultValue: "Very fast" }), className: "perf-preview__speed-label--fast" };
}

export function PerformancePreview({ preview, availableMemoryGb, totalMemoryGb, gpuVramTotalGb, compact, actualDiskSizeGb, fitCacheGb, moeCpuLayers = null, fitEnabled = true }: PerformancePreviewProps) {
  const { t } = useTranslation("common");
  const diskGb = actualDiskSizeGb ?? preview.diskSizeGb;
  const heldCacheGb = fitCacheGb ?? preview.optimizedCacheGb;
  // On an NVIDIA card a GGUF is judged by what llama.cpp holds on the card (its expert split for a mixture of
  // experts), not the whole file: input embeddings stay in system RAM and the compute buffer is added.
  const cardSplit = fitCacheGb == null ? cardSplitFor(preview, moeCpuLayers) : null;
  const fitStatus = getCacheFitStatus(
    heldCacheGb, diskGb, totalMemoryGb, preview.bits, gpuVramTotalGb, cardSplit?.gpuGb,
    cardSplit ? usableCardGb(preview) : null,
  );
  // What llama.cpp always keeps in system RAM (input embeddings; Qwen4's 13 GB per-layer token table), apart from
  // experts moved there, so the RAM line is not read as a spill.
  const embeddingsGb = preview.moeOffload?.hostGb ?? preview.cardNeed?.hostGb;
  const cacheDelta = preview.baselineCacheGb - preview.optimizedCacheGb;
  const compressed = cacheDelta > 0.05;
  const qualityDelta = preview.qualityPercent - 100;
  const cacheMax = Math.max(preview.baselineCacheGb, totalMemoryGb * 0.6, 1);
  // The bar is a share of the card on an NVIDIA host (the cache lives there) and of system memory otherwise.
  const onCard = preview.memory?.kind === "vram";
  const memoryBase = onCard ? preview.memory?.totalGb ?? 0 : totalMemoryGb;
  // A chat model loaded now gives its memory back when this one loads, so it is not "in use" (Bonsai 27B's 5.7 GB
  // made Qwen4 look short of room): its card memory on an NVIDIA host, its RAM elsewhere.
  const reclaimGb = Math.max(0, preview.memory?.reclaimableGb ?? 0);
  const memoryUsedNow = onCard
    ? Math.max(0, (preview.memory?.totalGb ?? 0) - (preview.memory?.freeGb ?? preview.memory?.totalGb ?? 0) - reclaimGb)
    : Math.max(0, totalMemoryGb - availableMemoryGb - reclaimGb);
  // A mixture of experts keeps some experts in system RAM when the whole file does not fit the card (FU-550), so
  // the card holds only its share: the bar said "will not start" for a 33 GB model that loads on a 24 GB card.
  // Off a card the weights are counted with the runtime share the fit badge and the load check add (B1416), so the
  // bar and the badge give the same need. A card split already holds llama.cpp's compute buffer, and an engine that
  // reports its own cache (``fitCacheGb``) is sized as it reports.
  const runtimeGb = !onCard && !cardSplit && fitCacheGb == null ? diskGb * CHAT_RUNTIME_SHARE : 0;
  const barWeightsGb = cardSplit ? Math.max(0, cardSplit.gpuGb - preview.optimizedCacheGb) : diskGb + runtimeGb;
  const speedMeasured = preview.speedSource === "measured";
  // A measured speed is labelled with the settings it was taken at; its verdict ("Very fast") stands only when those
  // are the settings now chosen.
  const measuredState = measuredSpeedState(preview);
  const speedLabel = measuredState === "differs" || measuredState === "unknown" ? null : getSpeedLabel(preview.estimatedTokS, t);
  const measuredAt = preview.measuredSettings
    ? measuredSettingsParts(preview.measuredSettings, {
        speculative: t("performancePreview.measuredSpeculative", { defaultValue: "speculative" }),
        visionOn: t("performancePreview.measuredVisionOn", { defaultValue: "Vision on" }),
        visionOff: t("performancePreview.measuredVisionOff", { defaultValue: "Vision off" }),
        expertsInRam: (count) => t("performancePreview.measuredExperts", { count, defaultValue: "{count} expert layers in RAM" }),
      }).join(", ")
    : null;
  const measuredNote = measuredState === "match" && measuredAt
    ? t("performancePreview.measuredAt", { settings: measuredAt, defaultValue: "measured at {settings}" })
    : measuredState === "differs" && measuredAt
      ? t("performancePreview.measuredAtOther", {
          settings: measuredAt,
          defaultValue: "measured at different settings ({settings})",
        })
      : measuredState === "unknown"
        ? t("performancePreview.measuredUnknown", { defaultValue: "measured, settings unknown" })
        : null;
  const offload = fitCacheGb == null ? offloadWarning(preview, moeCpuLayers, fitEnabled) : null;
  const offloadText = offload == null
    ? null
    : offload.kind === "dense"
      ? t("performancePreview.denseOffload", {
          defaultValue:
            "Not all of this model fits on the GPU at these settings, so llama.cpp runs part of it on the CPU. Expect much slower replies.",
        })
      : offload.level === "warn"
        ? t("performancePreview.expertsOffloadWarn", {
            layers: offload.layers,
            total: offload.total,
            defaultValue: "About {layers} of {total} expert layers will run on the CPU. Expect noticeably slower replies.",
          })
        : t("performancePreview.expertsOffloadNote", {
            layers: offload.layers,
            total: offload.total,
            defaultValue: "About {layers} of {total} expert layers will run on the CPU, so replies will be somewhat slower.",
          });
  const speedTitle = speedMeasured
    ? t("performancePreview.speedMeasuredTitle", {
        defaultValue: "Median of your own recent runs of this model with this cache strategy.",
      })
    : t("performancePreview.speedEstimateTitle", {
        defaultValue: "Estimated from memory bandwidth ({bandwidth}) and the weights read per token. Your own runs replace it once you have used the model.",
        bandwidth: preview.bandwidthLabel && preview.bandwidthGbps
          ? `${preview.bandwidthLabel}, ${preview.bandwidthGbps} GB/s${preview.bandwidthKnown ? "" : ", guessed"}`
          : "unknown",
      });
  const cacheLabel = t("performancePreview.cacheLabel", { defaultValue: "Cache" });

  return (
    <div className={`perf-preview${compact ? " perf-preview--compact" : ""}`}>
      <div className="perf-preview__header">
        <span className="eyebrow">{t("performancePreview.heading", { defaultValue: "Performance preview" })}</span>
        <span className={`badge ${fitStatus.className}`}>{fitStatus.label}</span>
      </div>

      {/* First, so a slider's effect on memory shows beside the slider without scrolling. */}
      <MemoryBar
        totalGb={memoryBase}
        usedNowGb={memoryUsedNow}
        weightsGb={barWeightsGb}
        withRuntime={runtimeGb > 0}
        cacheGb={heldCacheGb}
        budget={preview.memory}
        hostGb={cardSplit?.ramGb}
        embeddingsGb={cardSplit ? embeddingsGb : undefined}
        reclaimGb={reclaimGb}
      />

      {fitStatus.advice ? (
        <p className="perf-preview__advice" role="note">
          {fitStatus.advice}
        </p>
      ) : null}

      {offloadText ? (
        <p
          className={`perf-preview__offload perf-preview__offload--${offload?.level}`}
          role="note"
          data-testid="perf-offload"
        >
          {offloadText}
        </p>
      ) : null}

      {cacheDelta > 0.1 ? (
        <div className="perf-preview__headline">
          <span className="perf-preview__headline-delta">
            {t("performancePreview.headlineDelta", {
              defaultValue: "{value} GB",
              value: fmt(cacheDelta),
            })}
          </span>
          <span className="perf-preview__headline-label">
            {t("performancePreview.headlineLabel", {
              defaultValue: "cache savings ({ratio}x compression)",
              ratio: fmt(preview.compressionRatio),
            })}
          </span>
        </div>
      ) : null}

      {/* CHAT-18: with an uncompressed cache the baseline and this setup are the same numbers, so only one column shows. */}
      <div className={`perf-preview__compare${compressed ? "" : " perf-preview__compare--single"}`}>
        {/* Baseline column */}
        {compressed ? (
        <div className="perf-preview__col">
          <span className="eyebrow">{t("performancePreview.baselineHeading", { defaultValue: "Baseline (FP16)" })}</span>
          <div className="metric-list">
            <ProgressRow
              label={cacheLabel}
              value={preview.baselineCacheGb}
              max={cacheMax}
              valueLabel={t("performancePreview.gbValue", {
                defaultValue: "{value} GB",
                value: fmt(preview.baselineCacheGb),
              })}
            />
            <div className="metric-row">
              <span>{t("performancePreview.speed", { defaultValue: "Speed" })}</span>
              <strong className="muted-text">{t("performancePreview.baselineSpeedValue", { defaultValue: "baseline" })}</strong>
            </div>
            <div className="metric-row">
              <span>{t("performancePreview.quality", { defaultValue: "Quality" })}</span>
              <strong>{t("performancePreview.baselineQualityValue", { defaultValue: "100%" })}</strong>
            </div>
          </div>
        </div>

        ) : null}
        {/* Arrow divider */}
        {compressed ? (
        <div className="perf-preview__arrow" aria-hidden="true">
          <span>{preview.bits > 0
            ? t("performancePreview.bitsLabel", { defaultValue: "{bits}-bit", bits: preview.bits })
            : t("performancePreview.f16Label", { defaultValue: "f16" })
          }</span>
        </div>
        ) : null}

        {/* Optimized column */}
        <div className="perf-preview__col perf-preview__col--accent">
          <span className="eyebrow">{compressed
            ? t("performancePreview.optimizedHeading", { defaultValue: "Optimized" })
            : t("performancePreview.thisSetupHeading", { defaultValue: "This setup (f16 cache)" })}</span>
          <div className="metric-list">
            <ProgressRow
              label={cacheLabel}
              value={preview.optimizedCacheGb}
              max={cacheMax}
              valueLabel={t("performancePreview.gbValue", {
                defaultValue: "{value} GB",
                value: fmt(preview.optimizedCacheGb),
              })}
              baseline={preview.baselineCacheGb}
              delta={cacheDelta > 0.05
                ? t("performancePreview.cacheDelta", {
                    defaultValue: "-{value} GB",
                    value: fmt(cacheDelta),
                  })
                : undefined}
              deltaPositive={cacheDelta > 0}
            />
            <div className="metric-row">
              <span>{t("performancePreview.speed", { defaultValue: "Speed" })}</span>
              <span className="metric-row-right" title={speedTitle}>
                <strong>{t("performancePreview.tokensPerSec", {
                  defaultValue: "{value} tok/s",
                  value: fmt(preview.estimatedTokS),
                })}</strong>
                {measuredNote ? null : (
                  <span className="perf-preview__speed-source muted-text">
                    {speedMeasured
                      ? t("performancePreview.speedMeasured", { defaultValue: "measured" })
                      : t("performancePreview.speedEstimate", { defaultValue: "est." })}
                  </span>
                )}
                {speedLabel ? (
                  <span className={`perf-preview__speed-label ${speedLabel.className}`}>
                    {speedLabel.label}
                  </span>
                ) : null}
              </span>
            </div>
            {measuredNote ? (
              <p
                className={`perf-preview__measured-at muted-text${measuredState === "match" ? "" : " perf-preview__measured-at--other"}`}
                data-testid="perf-measured-at"
              >
                {measuredNote}
              </p>
            ) : null}
            <div className="metric-row">
              <span>{t("performancePreview.quality", { defaultValue: "Quality" })}</span>
              <span className="metric-row-right">
                <strong>{t("performancePreview.percentValue", {
                  defaultValue: "{value}%",
                  value: fmt(preview.qualityPercent, 1),
                })}</strong>
                {preview.qualityPercent < 100 ? (
                  // A compressed cache's quality comes from a table per bit width, not from this model.
                  <span className="perf-preview__speed-source muted-text" data-testid="perf-quality-estimate">
                    {t("performancePreview.speedEstimate", { defaultValue: "est." })}
                  </span>
                ) : null}
                {qualityDelta < -0.1 ? (
                  <span className="delta-badge delta-badge--negative">
                    {t("performancePreview.percentValue", {
                      defaultValue: "{value}%",
                      value: fmt(qualityDelta, 1),
                    })}
                  </span>
                ) : null}
              </span>
            </div>
          </div>
        </div>
      </div>

      <p className="perf-preview__source muted-text">
        {preview.archSource === "config" || preview.archSource === "gguf"
          ? t("performancePreview.sourceModel", {
              defaultValue: "Cache sized from the model's own {source}.",
              source: preview.archSource === "gguf" ? "GGUF header" : "config",
            })
          : preview.archSource === "hub"
          ? t("performancePreview.sourceHub", {
              defaultValue: "Cache sized from the model's config on Hugging Face.",
            })
          : t("performancePreview.sourceEstimate", {
              defaultValue: "Rough cache estimate from the parameter count; it gets exact once the model is downloaded.",
            })}
      </p>

      <div className="perf-preview__footer">
        <span className="perf-preview__stat">{t("performancePreview.diskStat", {
          defaultValue: "Disk: {value} GB",
          value: fmt(diskGb),
        })}</span>
        {compressed ? (
          <span className="perf-preview__stat">{t("performancePreview.compressionStat", {
            defaultValue: "{ratio}x compression",
            ratio: fmt(preview.compressionRatio),
          })}</span>
        ) : null}
      </div>
    </div>
  );
}
