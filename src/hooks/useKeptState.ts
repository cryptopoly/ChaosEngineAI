import { useEffect, useState, type Dispatch, type SetStateAction } from "react";

/** Values of the same sort as the first one: a number that was not one (a field being typed in) is stored as null. */
function sameSort(kept: unknown, first: unknown): boolean {
  if (first === null) return kept !== undefined;
  return kept !== null && typeof kept === typeof first && Array.isArray(kept) === Array.isArray(first);
}

/**
 * `useState` for one field of a form that is there again when the page is loaded again in the same window (IMG-04). A new
 * window and a new start of the app begin with `first`; where the page may not keep anything, every load does.
 */
export function useKeptState<T>(key: string, first: T): [T, Dispatch<SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => {
    try {
      const kept: unknown = JSON.parse(window.sessionStorage.getItem(key) ?? "");
      return sameSort(kept, first) ? (kept as T) : first;
    } catch {
      return first;
    }
  });
  useEffect(() => {
    try {
      window.sessionStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Full, or not allowed: a reload starts this field again.
    }
  }, [key, value]);
  return [value, setValue];
}
