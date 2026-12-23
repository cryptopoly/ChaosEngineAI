import { useSyncExternalStore, type SetStateAction } from "react";

/**
 * PF-7: what is typed in the composer. It is kept beside React's state, and only the composer follows it, so a key
 * press renders the composer and not the whole app. It stays while another page is open.
 */
export class DraftText {
  private text = "";
  private readonly followers = new Set<() => void>();

  readonly get = (): string => this.text;

  readonly set = (next: SetStateAction<string>): void => {
    const text = typeof next === "function" ? next(this.text) : next;
    if (text === this.text) return;
    this.text = text;
    for (const follow of [...this.followers]) follow();
  };

  readonly subscribe = (follow: () => void): (() => void) => {
    this.followers.add(follow);
    return () => void this.followers.delete(follow);
  };
}

export function useDraftText(draft: DraftText): string {
  return useSyncExternalStore(draft.subscribe, draft.get, draft.get);
}
