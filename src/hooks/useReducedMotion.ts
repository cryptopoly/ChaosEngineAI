/** Whether the system asks for less movement; follows the setting while the page is open. */
import { useSyncExternalStore } from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

function subscribe(changed: () => void): () => void {
  const asked = window.matchMedia(QUERY);
  asked.addEventListener("change", changed);
  return () => asked.removeEventListener("change", changed);
}

export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribe, () => window.matchMedia(QUERY).matches, () => false);
}
