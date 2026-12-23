import { useRef } from "react";

/** The same object as before while what is in it is the same: each poll brings a new copy of what did not change. */
export function useSteady<T>(value: T): T {
  const kept = useRef(value);
  if (kept.current !== value && JSON.stringify(kept.current) !== JSON.stringify(value)) kept.current = value;
  return kept.current;
}
