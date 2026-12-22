/**
 * Whether an element is on the screen, or close enough to it to start loading. A card flown past in a fast scroll
 * never counts as near (it has to stay a moment), so the backend is not asked for hundreds of pictures nobody saw.
 */
import { useEffect, useState, type RefObject } from "react";

/** Inside the page's own scroll area only `scrollMargin` counts; a web view too old to know it loads a card as it
 * comes into view. */
const NEAR = { rootMargin: "300px", scrollMargin: "300px" } as IntersectionObserverInit;
const NEAR_AFTER_MS = 100;

/** `near` false: only while it is really on the screen, at once. `watching` false: the last answer stays. */
export function useNearScreen(target: RefObject<Element | null>, near = true, watching = true): boolean {
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = target.current;
    if (!watching) return undefined;
    if (!el || typeof IntersectionObserver === "undefined") {
      setSeen(true);
      return undefined;
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const observer = new IntersectionObserver((entries) => {
      clearTimeout(timer);
      if (near && entries[entries.length - 1].isIntersecting) timer = setTimeout(() => setSeen(true), NEAR_AFTER_MS);
      else setSeen(entries[entries.length - 1].isIntersecting);
    }, near ? NEAR : undefined);
    observer.observe(el);
    return () => {
      clearTimeout(timer);
      observer.disconnect();
    };
  }, [target, near, watching]);
  return seen;
}
