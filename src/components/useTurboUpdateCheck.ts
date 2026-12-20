/**
 * Asks the backend once per app session whether llama-server-turbo has a newer commit upstream, so the TurboQuant
 * card can offer "Update available" (B1362). The probe runs `git ls-remote`, so its answer is shared by every launch
 * dialog and asked again only after an install or update finishes.
 */
import { useEffect, useRef, useState } from "react";
import { checkTurboUpdate } from "../api";

let cached: Promise<boolean> | null = null;

/** One shared answer per session; a failed ask is forgotten so the next dialog asks again. */
export function probeTurboUpdate(): Promise<boolean> {
  if (!cached) {
    cached = checkTurboUpdate()
      .then((info) => Boolean(info.updateAvailable))
      .catch(() => {
        cached = null;
        return false;
      });
  }
  return cached;
}

/** Test hook: forget the shared answer. */
export function resetTurboUpdateCheck() {
  cached = null;
}

/** True when an update for llama-server-turbo is available; asks only while `enabled`. `installing` going from true
 * to false (an install or update finished) asks again. */
export function useTurboUpdateCheck(enabled: boolean, installing: boolean): boolean {
  const [available, setAvailable] = useState(false);
  const wasInstalling = useRef(installing);

  useEffect(() => {
    if (wasInstalling.current && !installing) resetTurboUpdateCheck();
    wasInstalling.current = installing;
  }, [installing]);

  useEffect(() => {
    if (!enabled || installing) return;
    let live = true;
    void probeTurboUpdate().then((value) => {
      if (live) setAvailable(value);
    });
    return () => {
      live = false;
    };
  }, [enabled, installing]);

  return enabled && available;
}
