import { useCallback, useRef } from "react";

/** The heading an element stands under: the last one before it in the smallest part of the page that has one, or that
 * part itself where its name is only a label. Never outside its dialog. */
export function headingAbove(element: Element): HTMLElement | null {
  for (let part = element.parentElement; part; part = part.parentElement) {
    const above = [...part.querySelectorAll<HTMLElement>("h1, h2, h3, h4, h5, h6")]
      .filter((heading) => heading.compareDocumentPosition(element) & Node.DOCUMENT_POSITION_FOLLOWING && heading.getClientRects().length > 0);
    if (above.length) return above[above.length - 1];
    if (part.matches('section[aria-label], [role="dialog"]')) return part;
  }
  return null;
}

/**
 * As a button's `ref`, for one that goes away when its work is done: if it had the keyboard, the heading above it gets
 * it, or the next Tab would start at the top of the page. Nothing scrolls. A dialog may then move it on.
 */
export function useFocusHandOn(): (element: HTMLElement | null) => void {
  const shown = useRef<HTMLElement | null>(null);
  return useCallback((element) => {
    const gone = shown.current;
    shown.current = element;
    if (element || !gone || document.activeElement !== gone) return;
    const heading = headingAbove(gone); // React clears the ref before it takes the element out of the page
    queueMicrotask(() => {
      if (!heading?.isConnected || (document.activeElement && document.activeElement !== document.body)) return;
      if (!heading.hasAttribute("tabindex")) heading.tabIndex = -1;
      heading.focus({ preventScroll: true });
    });
  }, []);
}
