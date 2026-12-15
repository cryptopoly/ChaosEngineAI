/**
 * How many variations, at what size, and what they cost, before anything is queued: 1, 2 or 4; Draft or Full size
 * (for one shot); the time from the estimate route asked with the count; the memory it needs; and Start, off with
 * the reason when it cannot run. Escape or Cancel closes it; focus goes back to the button that opened it, or stays
 * in the panel when that button is gone or outside it.
 */
import { useEffect, useRef, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { DIALOG_FOCUSABLE } from "../../../hooks/useDialogFocus";
import type { StoryboardEstimate } from "../../../api/storyboard";
import type { StoryboardSize, VariationCount } from "../../../types";
import { sizeText, type TFn } from "../qualityText";
import { modelsMissingReason } from "../storyboardLogic";
import { VARIATION_COUNTS, variationMemoryText, variationTimeText, type VariationAction } from "./variationsLogic";

export interface MorePopoverProps {
  /** Ids inside the popover start with this. */
  idBase: string;
  action: VariationAction;
  /** The heading; null leaves it out (a dialog that has its own). Defaults to the action's name. */
  title?: string | null;
  /** A line under the heading: where the clips start from ("From picture 2"). */
  source?: string | null;
  count: VariationCount;
  onCount: (count: VariationCount) => void;
  /** Draft or full size. Null: each at the size of the take it varies, and no choice is offered (several shots). */
  draft: boolean | null;
  onDraft?: (draft: boolean) => void;
  sizes?: { draft?: StoryboardSize | null; full?: StoryboardSize | null };
  /** Variations in all (the count times the shots), for the time line. */
  total: number;
  estimate: StoryboardEstimate | null;
  loading: boolean;
  /** Why Start is off: the lead holds the project, the shot is locked, too many takes, nothing to make. */
  blocked: string | null;
  starting?: boolean;
  /** Said after a Start that did not take. */
  failed?: string | null;
  onStart: () => void;
  onCancel: () => void;
  /** Controls shown before the count (the several-shots dialog's pictures-or-clips choice). */
  children?: ReactNode;
}

/**
 * Where focus goes when the popover closes with focus inside it: the button that opened it while that is still there
 * and in the same panel; else the panel's first control. The panel can open with the popover ready (from a card's
 * menu, or from a picture shown large that has closed), and focus must not land behind the panel or on nothing.
 */
export function popoverFocusBack(back: HTMLElement | null, host: HTMLElement | null): HTMLElement | null {
  if (back?.isConnected && (!host || host.contains(back))) return back;
  return host?.isConnected ? host.querySelector<HTMLElement>(DIALOG_FOCUSABLE) : null;
}

export function MorePopover(props: MorePopoverProps) {
  const { idBase, action, count, draft, total, estimate, loading, blocked } = props;
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const root = useRef<HTMLElement>(null);
  const opener = useRef<HTMLElement | null>(typeof document !== "undefined" && document.activeElement instanceof HTMLElement ? document.activeElement : null);
  useEffect(() => {
    const host = root.current?.closest<HTMLElement>('.variations, [role="dialog"]') ?? null;
    if (!root.current?.contains(document.activeElement)) root.current?.querySelector<HTMLElement>("input[data-count]:checked")?.focus();
    const back = opener.current;
    return () => {
      // Focus was inside and went with it: give it back. A click elsewhere keeps its own focus.
      const lost = !document.activeElement || document.activeElement === document.body;
      if (lost) popoverFocusBack(back, host)?.focus();
    };
  }, []);

  const missing = modelsMissingReason(estimate);
  // The backend's own refusal of this request (a shot with no picture, the take limit), once its answer is in.
  const reason = blocked ?? missing ?? (loading ? null : estimate?.refusal ?? null);
  const off = reason !== null || Boolean(props.starting);
  const title =
    props.title !== undefined
      ? props.title
      : action === "more-stills"
        ? t("variations.morePictures", { defaultValue: "More pictures" })
        : props.source
          ? t("variations.moreClipsFrom", { defaultValue: "More clips from this picture" })
          : t("variations.moreClips", { defaultValue: "More clips" });
  const sized = (label: string, size: StoryboardSize | null | undefined) => (size ? `${label} ${sizeText(size)}` : label);
  const memory = variationMemoryText(tf, estimate);

  return (
    <section
      ref={root}
      className="variations-popover"
      role="group"
      aria-labelledby={title ? `${idBase}-title` : undefined}
      aria-label={title ? undefined : t("variations.howMany", { defaultValue: "How many?" })}
      onKeyDown={(event) => {
        if (event.key !== "Escape") return;
        event.preventDefault();
        event.stopPropagation();
        props.onCancel();
      }}
    >
      {title ? <h4 id={`${idBase}-title`} className="variations-popover__title">{title}</h4> : null}
      {props.source ? <p className="muted-text variations-popover__source">{props.source}</p> : null}
      {props.children}
      <fieldset className="variations-popover__field variations-popover__count">
        <legend className="preset-row-label">{t("variations.howMany", { defaultValue: "How many?" })}</legend>
        <div className="preset-row">
          {VARIATION_COUNTS.map((choice) => (
            <label key={choice} className={`preset-pill variations-popover__pill${count === choice ? " active" : ""}`}>
              <input
                type="radio"
                className="variations-popover__radio"
                name={`${idBase}-count`}
                value={choice}
                checked={count === choice}
                data-count=""
                onChange={() => props.onCount(choice)}
              />
              <span className="preset-pill-label">{choice}</span>
            </label>
          ))}
        </div>
      </fieldset>
      {draft !== null && props.onDraft ? (
        <fieldset className="variations-popover__field variations-popover__sizes">
          <legend className="preset-row-label">{t("variations.size", { defaultValue: "Size" })}</legend>
          <label className="check-row">
            <input type="radio" name={`${idBase}-size`} checked={draft} onChange={() => props.onDraft?.(true)} />
            {sized(t("variations.sizeDraft", { defaultValue: "Draft" }), props.sizes?.draft)}
          </label>
          <label className="check-row">
            <input type="radio" name={`${idBase}-size`} checked={!draft} onChange={() => props.onDraft?.(false)} />
            {sized(t("variations.sizeFull", { defaultValue: "Full size" }), props.sizes?.full)}
          </label>
          {draft ? (
            <p className="muted-text variations-popover__note">
              {t("variations.draftNote", { defaultValue: "A draft is a sketch. The final pass makes it again at full size." })}
            </p>
          ) : null}
        </fieldset>
      ) : draft === null ? (
        <p className="muted-text variations-popover__note">
          {t("variations.eachSize", { defaultValue: "Each variation is made at the size of the take it varies." })}
        </p>
      ) : null}
      <div className="variations-popover__cost" aria-live="polite">
        <p className="variations-popover__time">
          {loading && !estimate ? t("variations.timeLoading", { defaultValue: "Working out the time…" }) : variationTimeText(tf, estimate, total)}
        </p>
        {memory ? <p className="muted-text">{memory}</p> : null}
      </div>
      {reason ? <p className="variations-popover__reason" role="note">{reason}</p> : null}
      {props.failed ? <p className="error-text" role="alert">{props.failed}</p> : null}
      <div className="variations-popover__actions">
        <button type="button" className="primary-button" disabled={off} title={reason ?? undefined} onClick={props.onStart}>
          {t("variations.start", { defaultValue: "Start" })}
        </button>
        <button type="button" className="secondary-button" onClick={props.onCancel}>
          {t("variations.cancel", { defaultValue: "Cancel" })}
        </button>
      </div>
    </section>
  );
}
