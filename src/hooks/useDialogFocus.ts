/**
 * Focus management for a modal dialog: focus moves in when it opens, Tab and Shift+Tab wrap inside it,
 * Escape calls `onEscape` (when given), and focus goes back to what had it before when it closes. While focus is in
 * another modal dialog opened over this one (a picture shown large from a panel), Tab is left to that dialog.
 */
import { useEffect, useRef, type RefObject } from "react";

// `summary`: a closed or open <details> group is a Tab stop; left out, Tab from it jumped back to the first control.
// A player with controls is one too: left out, Tab from a clip shown large jumped back to the first control, so the
// buttons under the clip could not be reached by keyboard.
export const DIALOG_FOCUSABLE =
  'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), details > summary:first-of-type, video[controls], audio[controls], [tabindex]:not([tabindex="-1"])';

/** Where Tab should land to stay inside a dialog with `count` stops. Null: let the browser move focus. */
export function trapTabTarget(count: number, index: number, shift: boolean): number | null {
  if (count <= 0) return null;
  if (index < 0) return shift ? count - 1 : 0;
  if (shift && index === 0) return count - 1;
  if (!shift && index === count - 1) return 0;
  return null;
}

/**
 * Focus is in another modal dialog that is neither this one nor around it: one opened over this one. Its own trap
 * moves Tab; this one pulling focus back would leave Tab stuck on the other's first control.
 */
export function focusInDialogAbove(dialog: Element | null, active: Element | null): boolean {
  if (!dialog || !active || dialog.contains(active)) return false;
  const other = active.closest('[aria-modal="true"]');
  return other !== null && other !== dialog && !other.contains(dialog);
}

export interface DialogFocusOptions {
  /** Escape closes the dialog. Leave unset for a dialog that must be answered. */
  onEscape?: () => void;
  /** "first" (default): the first control, or the one marked data-autofocus. "container": the dialog itself (give it tabIndex -1). */
  initialFocus?: "first" | "container";
  /** For a dialog that stays mounted and renders nothing while closed: whether it is open now. Default true. */
  active?: boolean;
}

export function useDialogFocus(ref: RefObject<HTMLElement | null>, options: DialogFocusOptions = {}) {
  const escape = useRef(options.onEscape);
  escape.current = options.onEscape;
  const initial = options.initialFocus ?? "first";
  const active = options.active ?? true;
  // What had focus before the dialog opened, read on the render that opens it: a field with autoFocus
  // inside the dialog takes focus before the effect below runs, and focus could then never go back.
  const opener = useRef<HTMLElement | null>(null);
  const wasActive = useRef(false);
  if (active && !wasActive.current && typeof document !== "undefined") {
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  }
  wasActive.current = active;

  useEffect(() => {
    if (!active) return undefined;
    const dialog = ref.current;
    const focused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const back = focused && !dialog?.contains(focused) ? focused : opener.current;
    if (dialog && !dialog.contains(document.activeElement)) {
      if (initial === "container") dialog.focus();
      else (dialog.querySelector<HTMLElement>("[data-autofocus]") ?? dialog.querySelector<HTMLElement>(DIALOG_FOCUSABLE))?.focus();
    }
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && escape.current) {
        event.preventDefault();
        escape.current();
        return;
      }
      if (event.key !== "Tab" || !dialog || focusInDialogAbove(dialog, document.activeElement)) return;
      const items = Array.from(dialog.querySelectorAll<HTMLElement>(DIALOG_FOCUSABLE));
      const target = trapTabTarget(items.length, items.indexOf(document.activeElement as HTMLElement), event.shiftKey);
      if (target !== null) {
        event.preventDefault();
        items[target].focus();
      } else if (items.length === 0) {
        event.preventDefault();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      if (back && back.isConnected) back.focus();
    };
  }, [ref, initial, active]);
}
