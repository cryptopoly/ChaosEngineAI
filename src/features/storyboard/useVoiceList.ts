/**
 * The voice list (`GET /api/voice/voices`), read once a session and shared by every voice picker and every place that
 * names a voice (polish review M1: after "Pick voices for me" the Cast step showed raw ids like "af_bella" until a
 * picker was opened). A failed read is kept with a Retry; it never shows the backend's own text.
 */
import { useCallback, useEffect, useState } from "react";
import { getVoices } from "../../api";
import type { VoiceEntry } from "../../types";

interface VoiceListState {
  voices: VoiceEntry[] | null;
  failed: boolean;
}

let state: VoiceListState = { voices: null, failed: false };
let pending: Promise<void> | null = null;
const listeners = new Set<(next: VoiceListState) => void>();

function publish(next: VoiceListState) {
  state = next;
  listeners.forEach((listener) => listener(next));
}

function read(): Promise<void> {
  if (!pending) {
    pending = getVoices()
      .then((voices) => publish({ voices, failed: false }))
      .catch(() => publish({ voices: state.voices, failed: true }))
      .finally(() => {
        pending = null;
      });
  }
  return pending;
}

/** The name of a stored voice id once the list is read, else the id itself. */
export function voiceDisplayName(id: string): string {
  return state.voices?.find((voice) => voice.id === id)?.name ?? id;
}

/** For tests: forget the list read so far. */
export function resetVoiceList() {
  state = { voices: null, failed: false };
  pending = null;
}

export interface VoiceList {
  voices: VoiceEntry[] | null;
  /** The list could not be read (the picker says so in plain words, with Retry). */
  failed: boolean;
  retry: () => void;
}

/** The shared voice list: read on first use; `enabled` false waits (nothing is asked). */
export function useVoiceList(enabled = true): VoiceList {
  const [current, setCurrent] = useState<VoiceListState>(state);
  useEffect(() => {
    listeners.add(setCurrent);
    setCurrent(state);
    if (enabled && state.voices === null && !state.failed) void read();
    return () => {
      listeners.delete(setCurrent);
    };
  }, [enabled]);
  const retry = useCallback(() => {
    publish({ voices: state.voices, failed: false });
    void read();
  }, []);
  return { voices: current.voices, failed: current.failed, retry };
}
