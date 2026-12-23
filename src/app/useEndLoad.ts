import { useEffect, useState } from "react";

/** ``send`` asks the backend to end the load, or to unload the model, and is done when that has happened. */
export type EndLoad = (send: () => Promise<unknown>) => Promise<void>;

/**
 * Cancel load, Unload, and Stop while a message waits for its model go out one at a time: a second one while the
 * backend still ends the load can keep it waiting for minutes. The first value is true from the click until the load
 * has ended (``loading`` is false again) or ``send`` is done.
 */
export function useEndLoad(loading: boolean): [boolean, EndLoad] {
  const [ending, setEnding] = useState<symbol | null>(null);
  useEffect(() => {
    if (!loading) setEnding(null);
  }, [loading]);
  const endLoad: EndLoad = async (send) => {
    if (ending) return;
    const mine = Symbol("end load");
    setEnding(mine);
    try {
      await send();
    } finally {
      setEnding((now) => (now === mine ? null : now)); // the next load may be ending by now
    }
  };
  return [ending !== null, endLoad];
}
