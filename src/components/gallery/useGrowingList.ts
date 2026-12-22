/**
 * A gallery draws its first cards at once and the next ones as the person scrolls towards them: drawing 2,000 cards
 * took a third of a second on opening, and again for every letter typed in the search.
 */
import { useEffect, useState } from "react";

export const GALLERY_STEP = 60;
/** More than a screen ahead, so the next cards are there before the end is seen. */
const AHEAD = { rootMargin: "1500px", scrollMargin: "1500px" } as IntersectionObserverInit;

export interface GrowingList<T> {
  shown: T[];
  /** The ref of an empty element after the list; null once everything is drawn. */
  end: ((el: HTMLElement | null) => void) | null;
}

export function useGrowingList<T>(items: T[]): GrowingList<T> {
  const [count, setCount] = useState(GALLERY_STEP);
  const [marker, setMarker] = useState<HTMLElement | null>(null);
  useEffect(() => {
    if (!marker) return undefined;
    if (typeof IntersectionObserver === "undefined") {
      setCount(Number.POSITIVE_INFINITY);
      return undefined;
    }
    // Watched afresh after each step: the first answer says whether the end is still close.
    const observer = new IntersectionObserver((entries) => {
      if (entries[entries.length - 1].isIntersecting) setCount((now) => now + GALLERY_STEP);
    }, AHEAD);
    observer.observe(marker);
    return () => observer.disconnect();
  }, [marker, count]);
  return items.length > count ? { shown: items.slice(0, count), end: setMarker } : { shown: items, end: null };
}
