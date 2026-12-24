import { useEffect, useRef, useState } from "react";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import { useTranslation } from "react-i18next";
import type { WarmModel } from "../../types";

/**
 * Phase 2.12: dropdown that lets the user send the next message through
 * a different warm model without changing the thread's default. Picking
 * an entry sets a one-turn override; the override clears after the
 * stream finishes (parent owns that lifecycle). Picking "Clear override"
 * (or unloading the chosen model) reverts to the session default.
 *
 * The menu only surfaces *warm* models (already resident) so the swap
 * is instantaneous — switching to a cold model would force a load and
 * defeat the "quick alt for one turn" framing.
 */
export interface MidThreadSwapMenuProps {
  warmModels: WarmModel[];
  /** The session's current default model ref (excluded from the list). */
  sessionModelRef: string | undefined;
  /** Currently-selected one-turn override, or null when none. */
  overrideRef: string | null;
  onSelect: (warm: WarmModel | null) => void;
  disabled?: boolean;
}

export function MidThreadSwapMenu({
  warmModels,
  sessionModelRef,
  overrideRef,
  onSelect,
  disabled,
}: MidThreadSwapMenuProps) {
  const { t } = useTranslation("chat");
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  // Focus moves into the list and back to the button when it closes. Escape is read on the list itself and stopped
  // there, so the model details popover around it stays open.
  useDialogFocus(popoverRef, { active: open });

  useEffect(() => {
    if (!open) return;
    const handler = (event: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  const candidates = warmModels.filter(
    (warm) => warm.ref !== sessionModelRef,
  );

  const selectedWarm = overrideRef
    ? warmModels.find((warm) => warm.ref === overrideRef) ?? null
    : null;

  if (candidates.length === 0 && !selectedWarm) return null;

  const triggerLabel = selectedWarm
    ? t("swapMenu.next", { name: truncateName(selectedWarm.name), defaultValue: "Next: {name}" })
    : t("swapMenu.sendVia", { defaultValue: "Send via..." });

  return (
    <div className="swap-menu" ref={wrapRef}>
      <button
        type="button"
        className={`secondary-button swap-menu__trigger${selectedWarm ? " swap-menu__trigger--active" : ""}`}
        onClick={() => setOpen((v) => !v)}
        disabled={disabled}
        title={
          selectedWarm
            ? t("swapMenu.nextGoesTo", { name: selectedWarm.name, defaultValue: "Next message will go to {name} (one-turn override)" })
            : t("swapMenu.sendThrough", { defaultValue: "Send the next message through a different warm model" })
        }
      >
        {triggerLabel}
        {selectedWarm ? (
          <span
            className="swap-menu__clear"
            role="button"
            tabIndex={0}
            aria-label={t("swapMenu.clearOverride", { defaultValue: "Clear override" })}
            title={t("swapMenu.clearOverride", { defaultValue: "Clear override" })}
            onClick={(e) => {
              e.stopPropagation();
              onSelect(null);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.stopPropagation();
                onSelect(null);
              }
            }}
          >
            ×
          </span>
        ) : null}
      </button>
      {open ? (
        <div
          ref={popoverRef}
          className="swap-menu__popover"
          onKeyDown={(event) => {
            if (event.key !== "Escape") return;
            event.stopPropagation();
            event.preventDefault();
            setOpen(false);
          }}
          role="dialog"
          aria-label={t("swapMenu.dialogAriaLabel", { defaultValue: "Pick a model for the next turn" })}
        >
          <div className="swap-menu__heading">
            <strong>{t("swapMenu.sendNextVia", { defaultValue: "Send next via" })}</strong>
            <small>{t("swapMenu.oneTurnNote", { defaultValue: "Override applies for one turn only." })}</small>
          </div>
          {candidates.length === 0 ? (
            <p className="muted-text" style={{ margin: "8px 0", fontSize: 11 }}>
              {t("swapMenu.noWarmModels", {
                defaultValue: "No other warm models available. Load a second model from Chat > Models to enable quick swaps.",
              })}
            </p>
          ) : (
            candidates.map((warm) => (
              <button
                key={warm.ref}
                type="button"
                className={`swap-menu__item${overrideRef === warm.ref ? " swap-menu__item--active" : ""}`}
                onClick={() => {
                  onSelect(warm);
                  setOpen(false);
                }}
              >
                <span className="swap-menu__item-name">{warm.name}</span>
                <span className="swap-menu__item-engine">{warm.engine}</span>
              </button>
            ))
          )}
          {selectedWarm ? (
            <button
              type="button"
              className="swap-menu__reset"
              onClick={() => {
                onSelect(null);
                setOpen(false);
              }}
            >
              {t("swapMenu.clearToDefault", { defaultValue: "Clear override (use thread default)" })}
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function truncateName(name: string): string {
  if (name.length <= 18) return name;
  return `${name.slice(0, 16)}…`;
}
