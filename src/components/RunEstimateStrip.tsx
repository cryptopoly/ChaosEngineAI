/**
 * Cost before the click: time, peak memory of total, and disk written, with
 * a Measured / Estimated basis, sitting directly above a Studio's primary
 * action. Updates (and the queue and busy lines) are announced politely. An unknown value reads as a
 * sentence, never as a blank, unless the Studio asks for unknown figures to be left out (`hideUnknown`).
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { BusyAdvice } from "../types";
import { busyAdviceText } from "./busyAdvice";
import "./studio/studio.css";

export type EstimateBasis = "measured" | "estimated";
export type EstimateRisk = "safe" | "caution" | "danger";

export interface RunEstimateQueue {
  /** What is running ahead, e.g. "Image Studio". */
  what: string;
  secondsLeft: number | null;
  /** Queue position, used when `what` is unknown. */
  position?: number;
}

export interface RunEstimateStripProps {
  /** When nothing is known yet, show one "Estimate: unknown until the first run" chip instead of three lines. */
  compactUnknown?: boolean;
  /** Leave a figure out when it is unknown, instead of saying "not estimated" (the pinned strip of a split Studio). */
  hideUnknown?: boolean;
  seconds: number | null;
  peakGb: number | null;
  totalGb: number | null;
  diskMb: number | null;
  basis: EstimateBasis | null;
  /** An estimate scaled from a measured run (not timed at these settings): the badge reads "Estimated from the measured run". */
  scaledFromMeasured?: boolean;
  risk: EstimateRisk;
  queue?: RunEstimateQueue | null;
  /** The machine is short of memory for this run beside what is already loaded (advice only). */
  busy?: BusyAdvice | null;
  /** Shown only at `danger`: the user must accept before running. */
  ack?: { checked: boolean; onChange: (checked: boolean) => void };
  /** Longer facts behind the memory figure (device, model size), shown as its tooltip. */
  memoryTitle?: string;
  /** The run is on a graphics card whose own memory the app cannot read: ``totalGb`` is not that memory, so it is not named
   * and nothing says that the run fits. */
  cardMemoryUnknown?: boolean;
  /** The figure is the graphics card's memory, not the computer's: the line says so. */
  onCard?: boolean;
  /** The model runs on the processor, where no time is known: said in the time's place, also with `hideUnknown`. */
  onProcessor?: boolean;
  /** The run fits only without the chat model, which the app unloads for it and loads again afterwards. */
  chatUnloads?: boolean;
  action: ReactNode;
}

/** Memory share of total at which the verdict turns caution / danger. */
export const CAUTION_SHARE = 0.7;
export const DANGER_SHARE = 0.92;

export function memoryRisk(peakGb: number | null, totalGb: number | null, fallback: EstimateRisk): EstimateRisk {
  if (peakGb == null || totalGb == null || totalGb <= 0) return fallback;
  const share = peakGb / totalGb;
  if (share > DANGER_SHARE) return "danger";
  if (share >= CAUTION_SHARE) return "caution";
  return "safe";
}

type TFn = (key: string, options: Record<string, unknown>) => string;

function oneDecimal(n: number): string {
  return String(Math.round(n * 10) / 10);
}

export function formatDuration(t: TFn, seconds: number): string {
  const total = Math.max(1, Math.round(seconds));
  if (total < 60) return t("estimate.duration.seconds", { defaultValue: "{n} s", n: total });
  if (total > 90 * 60) {
    const minutes = Math.round(total / 60);
    const [h, rest] = [Math.floor(minutes / 60), minutes % 60];
    return rest === 0
      ? t("clipsPage.hours", { defaultValue: "{h} h", h })
      : t("clipsPage.hoursMinutes", { defaultValue: "{h} h {m} min", h, m: rest });
  }
  const m = Math.floor(total / 60);
  const s = total % 60;
  if (s === 0) return t("estimate.duration.minutes", { defaultValue: "{n} min", n: m });
  return t("estimate.duration.minutesSeconds", { defaultValue: "{m} min {s} s", m, s });
}

export function formatGb(t: TFn, gb: number): string {
  return t("estimate.size.gb", { defaultValue: "{n} GB", n: oneDecimal(gb) });
}

export function formatDisk(t: TFn, mb: number): string {
  if (mb >= 1000) return formatGb(t, mb / 1000);
  return t("estimate.size.mb", { defaultValue: "{n} MB", n: Math.max(1, Math.round(mb)) });
}

export function RunEstimateStrip({ compactUnknown, hideUnknown, seconds, peakGb, totalGb, diskMb, basis, scaledFromMeasured, risk, queue, busy, ack, memoryTitle, cardMemoryUnknown, onCard, onProcessor, chatUnloads, action }: RunEstimateStripProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const share = cardMemoryUnknown ? risk : memoryRisk(peakGb, totalGb, risk);
  // The page's own judgement leads: red when it says the run may fail and never for one it says fits (a model measured
  // to fill nearly all the memory), and no green figure beside a warning.
  const memoryBand = risk === "danger" ? "danger" : risk === "caution" || share !== "safe" ? "caution" : "safe";
  const memoryClass = cardMemoryUnknown && memoryBand === "safe" ? "unknown" : memoryBand;

  const timeText =
    seconds == null && onProcessor
      ? t("estimate.onProcessor", { defaultValue: "Slow without a graphics card; the time is not known" })
      : seconds == null
      ? t("estimate.timeUnknown", { defaultValue: "Time: unknown until the first run" })
      : t("estimate.time", { defaultValue: "About {time}", time: formatDuration(tf, seconds) });
  const memoryText =
    peakGb == null || totalGb == null
      ? t("estimate.memoryUnknown", { defaultValue: "Memory: not estimated" })
      : cardMemoryUnknown
      ? t("estimate.memoryPeak", { defaultValue: "Peak {peak}", peak: formatGb(tf, peakGb) })
      : onCard
      ? t("clipsPage.memoryOnCard", { defaultValue: "Peak {peak} of {total} graphics memory", peak: formatGb(tf, peakGb), total: formatGb(tf, totalGb) })
      : t("estimate.memory", { defaultValue: "Peak {peak} of {total}", peak: formatGb(tf, peakGb), total: formatGb(tf, totalGb) });
  const diskText =
    diskMb == null
      ? t("estimate.diskUnknown", { defaultValue: "Disk: not estimated" })
      : t("estimate.disk", { defaultValue: "Writes {size}", size: formatDisk(tf, diskMb) });

  const showTime = !hideUnknown || seconds != null || onProcessor;
  const showMemory = !hideUnknown || (peakGb != null && totalGb != null);
  const showDisk = !hideUnknown || diskMb != null;
  // The separator dot hangs off the time and memory figures: the last figure shown must not carry one.
  const lastClass = (isLast: boolean) => (hideUnknown && isLast ? " run-estimate__item--last" : "");

  let queueText: string | null = null;
  if (queue) {
    queueText =
      queue.what && queue.secondsLeft != null
        ? t("estimate.queueRunning", {
            defaultValue: "{what} is running, about {time} left. Yours starts after it.",
            what: queue.what,
            time: formatDuration(tf, queue.secondsLeft),
          })
        : t("estimate.queuePosition", {
            defaultValue: "Waiting for another job to finish (position {position})",
            position: queue.position ?? 1,
          });
  }

  return (
    <div className={`run-estimate run-estimate--${risk}`}>
      <div className="run-estimate__row">
        <div className="run-estimate__items" aria-live="polite">
          {compactUnknown && seconds == null && peakGb == null && diskMb == null ? (
            <span className="badge subtle run-estimate__unknown">
              {t("estimate.unknownChip", { defaultValue: "Estimate: unknown until the first run" })}
            </span>
          ) : (
          <>
          {showTime ? (
          <span className={`run-estimate__item run-estimate__item--time${lastClass(!showMemory && !showDisk)}`}>{timeText}</span>
          ) : null}
          {showMemory ? (
          <span className={`run-estimate__item run-estimate__item--memory run-estimate__item--${memoryClass}${lastClass(!showDisk)}`} title={memoryTitle}>
            {memoryText}
            {memoryBand !== "safe" ? (
              <span className="sr-only">
                {" "}
                {memoryBand === "danger"
                  ? t("estimate.band.danger", { defaultValue: "(danger: may not fit)" })
                  : t("estimate.band.caution", { defaultValue: "(caution: close to the limit)" })}
              </span>
            ) : null}
          </span>
          ) : null}
          {showDisk ? <span className={`run-estimate__item run-estimate__item--disk${lastClass(true)}`}>{diskText}</span> : null}
          </>
          )}
          {basis ? (
            <span
              className={`badge subtle run-estimate__basis run-estimate__basis--${basis}`}
              title={
                basis === "measured"
                  ? t("estimate.measuredTitle", { defaultValue: "Timed on this machine for this model and preset." })
                  : scaledFromMeasured
                    ? t("estimate.scaledTitle", { defaultValue: "Scaled from a timed run at the model's default settings; not timed at these settings." })
                    : t("estimate.estimatedTitle", { defaultValue: "From the model card or a similar machine; not timed here yet." })
              }
            >
              {basis === "measured"
                ? t("estimate.measured", { defaultValue: "Measured" })
                : scaledFromMeasured
                  ? t("estimate.scaled", { defaultValue: "Estimated from the measured run" })
                  : t("estimate.estimated", { defaultValue: "Estimated" })}
            </span>
          ) : null}
        </div>
        <div className="run-estimate__action">{action}</div>
      </div>
      {/* The live region is always mounted: a region that appears with its text already in it is not announced. */}
      <div className="run-estimate__notes" aria-live="polite">
        {queueText ? <p className="run-estimate__queue">{queueText}</p> : null}
        {cardMemoryUnknown && peakGb != null ? (
          <p className="run-estimate__queue">
            {t("estimate.cardMemoryUnknown", { defaultValue: "The app cannot read how much memory your graphics card has, so this may not fit." })}
          </p>
        ) : null}
        {chatUnloads ? (
          <p className="run-estimate__queue">
            {t("estimate.chatUnloads", { defaultValue: "The chat model is unloaded while this renders and loaded again afterwards." })}
          </p>
        ) : null}
        {busy && busy.level !== "ok" && busy.message ? <p className="run-estimate__queue run-estimate__busy">{busyAdviceText(busy)}</p> : null}
      </div>
      {risk === "danger" && ack ? (
        <label className="check-row run-estimate__ack">
          <input type="checkbox" checked={ack.checked} onChange={(event) => ack.onChange(event.target.checked)} />
          {t("estimate.dangerAck", { defaultValue: "Run anyway. I accept that the backend may crash." })}
        </label>
      ) : null}
    </div>
  );
}
