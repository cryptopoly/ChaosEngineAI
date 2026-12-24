import { useSyncExternalStore, type SetStateAction } from "react";

/**
 * A value of the Compare page that stays while another page is open, so a run goes on and its answers are there on the
 * way back (CHAT-11). Not over a reload: Compare does not save its runs.
 */
export class Kept<T> {
  private readonly followers = new Set<() => void>();

  constructor(private value: T) {}

  readonly get = (): T => this.value;

  readonly set = (next: SetStateAction<T>): void => {
    this.value = typeof next === "function" ? (next as (value: T) => T)(this.value) : next;
    for (const follow of [...this.followers]) follow();
  };

  readonly subscribe = (follow: () => void): (() => void) => {
    this.followers.add(follow);
    return () => void this.followers.delete(follow);
  };
}

export function useKept<T>(kept: Kept<T>): [T, (next: SetStateAction<T>) => void] {
  return [useSyncExternalStore(kept.subscribe, kept.get, kept.get), kept.set];
}
