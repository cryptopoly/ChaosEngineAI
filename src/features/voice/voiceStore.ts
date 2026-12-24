import { useSyncExternalStore } from "react";

/**
 * State that outlives the page it is shown on: a recording, a queue, a run and a typed text are still there when the
 * person comes back from another page. Each store is made once, in the module that owns it.
 */
export interface VoiceStore<T> {
  get: () => T;
  set: (next: T | ((now: T) => T)) => void;
  subscribe: (follow: () => void) => () => void;
}

export function voiceStore<T>(first: T): VoiceStore<T> {
  let value = first;
  const followers = new Set<() => void>();
  return {
    get: () => value,
    set: (next) => {
      const now = typeof next === "function" ? (next as (before: T) => T)(value) : next;
      if (Object.is(now, value)) return;
      value = now;
      for (const follow of [...followers]) follow();
    },
    subscribe: (follow) => {
      followers.add(follow);
      return () => void followers.delete(follow);
    },
  };
}

/** The store's value, or with ``pick`` one plain value from it: the component draws again only when that changes. */
export function useVoiceStore<T>(store: VoiceStore<T>): T;
export function useVoiceStore<T, P extends string | number | boolean>(store: VoiceStore<T>, pick: (value: T) => P): P;
export function useVoiceStore<T, P>(store: VoiceStore<T>, pick?: (value: T) => P): T | P {
  const read = () => (pick ? pick(store.get()) : store.get());
  return useSyncExternalStore(store.subscribe, read, read);
}
