import { useEffect, useRef } from "react";

/** The backend moves the engines' own Python after an app update in 2 to 3 s; twice that leaves room on a slow disk. */
export const LOOK_AGAIN_MS = 6000;

/**
 * An engine that reads as not installed may only be in repair: right after an app update the backend works on it in the
 * background. So the first "missing" is asked about once more, and only once, so that the Studio does not go on offering
 * an install of what is there.
 */
export function useLookAgain(missing: boolean, look: () => Promise<unknown>) {
  const looked = useRef(false);
  const again = useRef(look);
  again.current = look;
  useEffect(() => {
    if (!missing || looked.current) return undefined;
    const timer = setTimeout(() => {
      looked.current = true;
      void again.current().catch(() => undefined);
    }, LOOK_AGAIN_MS);
    return () => clearTimeout(timer);
  }, [missing]);
}
