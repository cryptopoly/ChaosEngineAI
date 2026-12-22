/**
 * As a button's `ref`: it takes the focus when it appears, for the Close button of a dialog whose job has just ended
 * (its Cancel button had the focus and is gone). Nothing scrolls: the result above it is what there is to read.
 */
export function focusOnMount(element: HTMLElement | null): void {
  element?.focus({ preventScroll: true });
}
