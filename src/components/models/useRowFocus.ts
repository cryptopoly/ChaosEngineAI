import { useCallback, useRef } from "react";
import { headingAbove } from "../../hooks/useFocusHandOn";

/** The row that went away with the keyboard on its button or menu, until the same row is drawn somewhere else. */
let left: { row: string; menu: boolean; keys: boolean } | null = null;

/**
 * As the `ref` of a row's controls. A model that starts to download moves to the upper part of the table, and back when
 * its download is deleted: that is another row for React, so the button that had the keyboard is gone (MS-14). The
 * controls of the same `row` take it over; when there are none, the heading above does.
 */
export function useRowFocus(row: string | undefined): (element: HTMLElement | null) => void {
  const shown = useRef<HTMLElement | null>(null);
  return useCallback(
    (element) => {
      const gone = shown.current;
      shown.current = element;
      if (element) {
        if (!row || left?.row !== row) return;
        const { menu, keys } = left;
        const next = element.querySelector<HTMLElement>(menu ? "summary" : ".model-row-action");
        if (!next) return;
        left = null;
        // Someone who works with the keyboard needs to see where they are; a page never jumps after a mouse click.
        next.focus({ preventScroll: !keys });
        return;
      }
      const active = document.activeElement;
      if (!row || !gone || !active || !gone.contains(active)) return;
      left = { row, menu: Boolean(active.closest("details")), keys: active.matches(":focus-visible") };
      const heading = headingAbove(gone); // React clears the ref before it takes the element out of the page
      queueMicrotask(() => {
        if (left?.row !== row) return;
        left = null;
        if (!heading?.isConnected || (document.activeElement && document.activeElement !== document.body)) return;
        if (!heading.hasAttribute("tabindex")) heading.tabIndex = -1;
        heading.focus({ preventScroll: true });
      });
    },
    [row],
  );
}
