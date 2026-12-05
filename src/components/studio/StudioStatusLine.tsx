/**
 * The one status line under a Studio's model picker: a dot, the model's
 * state (ready, loads on first run, not installed), its size and any short
 * facts, then a Details button. The popover behind Details holds the longer
 * runtime facts (engine, device, model chips, engine banner) so they are
 * said once and only on request.
 *
 * Keyboard: the button toggles the popover; Escape closes it and returns
 * focus to the button; a click outside closes it.
 */
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { formatGb } from "../RunEstimateStrip";
import { SUMMARY_SEPARATOR } from "../studioSummary";
import "./studio.css";

export type StudioModelState = "ready" | "loadsOnFirstRun" | "notInstalled";

export interface StudioStatusLineProps {
  state: StudioModelState;
  /** Replaces the sentence for `state`, e.g. "Loading into memory…". The dot keeps the state's colour. */
  label?: string;
  /** Size on disk (or of the download when not installed). Left out when unknown. */
  sizeGb?: number | null;
  /** Short facts after the size, e.g. "makes sound". Unset entries are skipped. */
  facts?: ReadonlyArray<string | false | null | undefined>;
  /** The next step beside the line, e.g. a Download button for a model that is not installed. */
  action?: ReactNode;
  /** What the Details popover shows. Without it there is no Details button. */
  details?: ReactNode;
  /** The popover starts open (stories and tests). */
  defaultDetailsOpen?: boolean;
}

type TFn = (key: string, options: Record<string, unknown>) => string;

/** The line's text: state, size, facts, joined the way disclosure summaries are. */
export function statusLineText(t: TFn, { state, label, sizeGb, facts }: Pick<StudioStatusLineProps, "state" | "label" | "sizeGb" | "facts">): string {
  const stateText =
    label ??
    (state === "ready"
      ? t("statusLine.ready", { defaultValue: "Ready" })
      : state === "loadsOnFirstRun"
        ? t("statusLine.loadsOnFirstRun", { defaultValue: "Installed, loads on first run" })
        : t("statusLine.notInstalled", { defaultValue: "Not installed" }));
  const parts: string[] = [stateText];
  if (sizeGb != null && Number.isFinite(sizeGb) && sizeGb > 0) parts.push(formatGb(t, sizeGb));
  for (const fact of facts ?? []) {
    if (typeof fact === "string" && fact.length > 0) parts.push(fact);
  }
  return parts.join(SUMMARY_SEPARATOR);
}

export function StudioStatusLine({ state, label, sizeGb, facts, action, details, defaultDetailsOpen }: StudioStatusLineProps) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(Boolean(defaultDetailsOpen));
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popoverId = useId();

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: MouseEvent) => {
      if (root.current && !root.current.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      trigger.current?.focus();
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className={`studio-status studio-status--${state}`} ref={root}>
      <span className="studio-status__dot" aria-hidden="true" />
      {/* Always mounted, so a change of state is announced. */}
      <span className="studio-status__text" role="status">
        {statusLineText(t as unknown as TFn, { state, label, sizeGb, facts })}
      </span>
      {details ? (
        <button
          type="button"
          ref={trigger}
          className="studio-status__details"
          aria-expanded={open}
          aria-controls={open ? popoverId : undefined}
          onClick={() => setOpen((value) => !value)}
        >
          {t("statusLine.details", { defaultValue: "Details" })}
        </button>
      ) : null}
      {action ? <span className="studio-status__action">{action}</span> : null}
      {details && open ? (
        <div
          id={popoverId}
          className="studio-status__popover"
          role="dialog"
          aria-label={t("statusLine.detailsTitle", { defaultValue: "Model and runtime details" })}
        >
          {details}
        </div>
      ) : null}
    </div>
  );
}
