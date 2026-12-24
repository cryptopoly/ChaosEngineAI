import { useCallback, useEffect, useRef } from "react";

/**
 * Where the keyboard goes when the card it was on is deleted: to the menu of the card that takes its place, of the last
 * one when there is none after it, or to the empty gallery's button. Call the answer with the card's place in the list
 * as its Delete is pressed. Nothing moves when the delete is turned down or the person went elsewhere meanwhile.
 */
export function useFocusAfterDelete(): (index: number) => void {
  const from = useRef<{ index: number; card: Element; page: Element } | null>(null);
  useEffect(() => {
    const was = from.current;
    if (!was || was.card.isConnected) return;
    from.current = null;
    if (document.activeElement && document.activeElement !== document.body) return;
    const cards = was.page.querySelectorAll('[role="listitem"]');
    const next = cards[Math.min(was.index, cards.length - 1)];
    const target = next ? next.querySelector<HTMLElement>(".action-menu > button") : was.page.querySelector<HTMLElement>(".empty-state button");
    target?.focus();
  });
  return useCallback((index: number) => {
    const card = document.activeElement?.closest('[role="listitem"]');
    const page = card?.closest(".gallery-page");
    from.current = card && page ? { index, card, page } : null;
  }, []);
}
