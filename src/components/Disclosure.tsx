/**
 * A native `<details>` group: the summary line shows the title and a muted
 * summary of the current values, so a collapsed group still tells the user
 * what is set. Keyboard and screen reader support come from the element.
 *
 * `changed` adds an "N changed" mark when values in the group differ from
 * the model's defaults, and `onReset` a Reset button beside it (D0175).
 * Reset sits beside the `<details>`, not inside it: a closed group hides
 * everything but its summary, and a button inside the summary would toggle it.
 *
 * Open state: pass `open` + `onToggle` to control it; otherwise it starts
 * at `defaultOpen`, or at what the surrounding `StudioShell` remembered.
 */
import { useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { DisclosureMemoryContext } from "./studioDisclosureMemory";
import "./studio/studio.css";

export interface DisclosureProps {
  id: string;
  title: string;
  /** Muted values shown next to the title, e.g. "BPM 120 · Key A minor". */
  summary?: string;
  /** How many values in the group differ from the model's defaults (see `changedCount`). */
  changed?: number;
  /** Puts the group's values back to the defaults. Offered only while `changed` is above zero. */
  onReset?: () => void;
  /** The Reset button's spoken label, where "the model's defaults" is not what it puts back. */
  resetLabel?: string;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (open: boolean) => void;
  children: ReactNode;
}

export function Disclosure({ id, title, summary, changed, onReset, resetLabel, defaultOpen, open, onToggle, children }: DisclosureProps) {
  const { t } = useTranslation("studio");
  const memory = useContext(DisclosureMemoryContext);
  const controlled = open !== undefined;
  const [inner, setInner] = useState<boolean>(() => memory?.isOpen(id) ?? defaultOpen ?? false);
  const isOpen = controlled ? open : inner;
  const hasChanges = typeof changed === "number" && changed > 0;
  const resettable = hasChanges && onReset !== undefined;

  return (
    <div className="disclosure-group">
      <details
        className={`disclosure${resettable ? " disclosure--resettable" : ""}`}
        id={`disclosure-${id}`}
        open={isOpen}
        onToggle={(event) => {
          const next = event.currentTarget.open;
          if (next === isOpen) return;
          if (!controlled) setInner(next);
          memory?.setOpen(id, next);
          onToggle?.(next);
        }}
      >
        <summary className="disclosure__summary">
          <svg
            className={`models-card__chevron${isOpen ? " is-open" : ""}`}
            width="12"
            height="12"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="9 18 15 12 9 6" />
          </svg>
          <span className="disclosure__title">{title}</span>
          {summary ? <span className="disclosure__values">{summary}</span> : null}
          {hasChanges ? (
            <span className="disclosure__changed">
              {t("disclosure.changed", { defaultValue: "{count, plural, one {# changed} other {# changed}}", count: changed })}
            </span>
          ) : null}
        </summary>
        <div className="disclosure__body">{children}</div>
      </details>
      {resettable ? (
        <button
          type="button"
          className="disclosure__reset"
          aria-label={resetLabel ?? t("disclosure.resetLabel", { defaultValue: "Reset {title} to the model's defaults", title })}
          onClick={onReset}
        >
          {t("disclosure.reset", { defaultValue: "Reset" })}
        </button>
      ) : null}
    </div>
  );
}
