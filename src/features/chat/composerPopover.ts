import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { DIALOG_FOCUSABLE } from "../../hooks/useDialogFocus";

/** useLayoutEffect in the browser; a plain effect where there is no document (a static render in a unit test). */
export const useBrowserLayoutEffect = typeof document === "undefined" ? useEffect : useLayoutEffect;

/**
 * Open state, placement and keyboard handling for a popover that opens from a button in the composer row
 * (Settings, model details): focus moves into it when it opens, Escape closes it and gives focus back to the
 * button, and a click outside, or focus going elsewhere (a prompt inserted into the message box), closes it. A
 * panel nested inside (Prompts, Keep going) handles its own Escape first: it stops the event, so it never
 * reaches the document. Escape is read there and not on the popover, because Keep going's button is put into the
 * popover through a portal and its React events do not pass through the popover.
 *
 * Placement: fixed to the window, above the composer's button row, from the row's left edge, no wider than the
 * row and no taller than the room above it. Fixed, because the thread panel clips what is inside it, and in a
 * short window the panel is lower than the popover.
 */
export function useComposerPopover(initiallyOpen = false) {
  const [open, setOpen] = useState(initiallyOpen);
  const [panelStyle, setPanelStyle] = useState<CSSProperties>({});
  const wrapRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  const close = useCallback((refocus: boolean) => {
    setOpen(false);
    if (refocus) buttonRef.current?.focus();
  }, []);

  useBrowserLayoutEffect(() => {
    if (!open) return;
    const place = () => {
      const row = wrapRef.current?.closest(".composer-button-row") ?? wrapRef.current;
      if (!row) return;
      const box = row.getBoundingClientRect();
      setPanelStyle({
        left: box.left,
        bottom: window.innerHeight - box.top + 6,
        maxWidth: box.width,
        maxHeight: Math.max(160, box.top - 14),
      });
    };
    place();
    window.addEventListener("resize", place);
    // Capture: the page, the thread panel or the window may be what scrolls.
    window.addEventListener("scroll", place, true);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDown = (event: MouseEvent | FocusEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(event.target as Node)) close(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      if (!wrapRef.current?.contains(event.target as Node)) return;
      event.preventDefault();
      close(true);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("focusin", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("focusin", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);

  useEffect(() => {
    if (open) panelRef.current?.querySelector<HTMLElement>(`summary, ${DIALOG_FOCUSABLE}`)?.focus();
  }, [open]);

  return { open, setOpen, close, wrapRef, buttonRef, panelRef, panelStyle };
}
