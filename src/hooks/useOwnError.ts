import { useRef, useState } from "react";

/**
 * For data the app reads again by itself. The function it gives back takes the error of a read, or null when the data
 * came: null takes down the error this reader put up and leaves any other. Errors have no timer, so without this the
 * error of a short outage would stand long after the data was there again.
 */
export function useOwnError(setError: (msg: string | null, only?: string) => void): (msg: string | null) => void {
  const latest = useRef(setError);
  latest.current = setError;
  const [tell] = useState(() => {
    let own: string | null = null;
    return (msg: string | null) => {
      if (msg !== null) latest.current(msg);
      else if (own !== null) latest.current(null, own);
      own = msg;
    };
  });
  return tell;
}
