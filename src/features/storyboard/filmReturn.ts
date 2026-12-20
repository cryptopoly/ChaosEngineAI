/**
 * The app page a film opened (a Models page, Settings) and that film's name, so the page can offer
 * "Back to {film}". Kept only while that page is the one on screen: the header clears it when another is opened.
 */
import { useSyncExternalStore } from "react";

export interface FilmReturn {
  tab: string;
  film: string;
  /** The model the film asked that page for (Music Models puts the film's music pick first, B1549). */
  pick?: string;
}

let opened: FilmReturn | null = null;
const listeners = new Set<() => void>();

export function setFilmReturn(next: FilmReturn | null): void {
  opened = next;
  listeners.forEach((listener) => listener());
}

export function useFilmReturn(): FilmReturn | null {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => opened,
    () => opened,
  );
}
