import { useLayoutEffect, useSyncExternalStore, type SetStateAction } from "react";
import type { ChatSession } from "../../types";
import { isUnsavedEmptySession } from "../../utils/chat";

const KEPT = "chat.draft.";
/** Where the text of a thread without a message is kept: there is one such thread at a time, and it is not saved. */
const NEW_THREAD = "new";

function placeOf(chatId: string | undefined, isNew: boolean): string {
  return isNew || !chatId ? NEW_THREAD : chatId;
}

function joined(...texts: string[]): string {
  return texts.filter((text) => text.trim()).join("\n\n");
}

/**
 * PF-7: what is typed in the composer. It is kept beside React's state, and only the composer follows it, so a key
 * press renders the composer and not the whole app. It stays while another page is open.
 *
 * CHAT-20: each chat has its own text, which a reload keeps. `get` and `set` are about the chat on the screen.
 */
export class DraftText {
  private readonly texts = new Map<string, string>();
  private text = this.keptText(NEW_THREAD);
  private chatId: string | undefined;
  private place = NEW_THREAD;
  private typed = false;
  /** What the chats that are not on the screen have attached. Pictures are too large to be kept over a reload. */
  private readonly pictures = new Map<string, string[]>();
  private readonly deleted = new Set<string>();
  private readonly followers = new Set<() => void>();

  readonly get = (): string => this.text;

  readonly set = (next: SetStateAction<string>): void => {
    this.typed = true;
    if (this.show(typeof next === "function" ? next(this.text) : next)) this.keepText(this.place, this.text);
  };

  readonly subscribe = (follow: () => void): (() => void) => {
    this.followers.add(follow);
    return () => void this.followers.delete(follow);
  };

  /** Another chat is on the screen, or the first message of this one was sent. Answers with the pictures that belong
   * in the composer now, or null when what is attached stays. */
  open(chatId: string | undefined, isNew: boolean, attached: string[]): string[] | null {
    const left = this.place;
    const same = chatId === this.chatId; // under its own name now, or a new thread again
    const startedForText = this.chatId === undefined && this.typed; // opened for what was typed while there was none
    this.chatId = chatId;
    this.place = placeOf(chatId, isNew);
    if (this.place === left) return null;
    const kept = this.keptText(this.place);
    const pictures = this.pictures.get(this.place) ?? [];
    this.pictures.delete(this.place); // from here on the composer has them
    if (same || (startedForText && !kept)) {
      this.keepText(left, "");
      this.show(joined(this.text, kept));
      this.keepText(this.place, this.text);
      return pictures.length > 0 ? [...attached, ...pictures] : null;
    }
    this.typed = false;
    this.show(kept);
    this.pictures.set(left, attached);
    return pictures;
  }

  /** A message that was not taken goes back to its chat, before what was typed there meanwhile, and nowhere when that
   * chat was deleted. Answers with the pictures that go into the composer now: none when it shows another chat. */
  putBack(chatId: string | undefined, isNew: boolean, text: string, pictures: string[]): string[] {
    if (chatId !== undefined && this.deleted.has(chatId)) return [];
    const place = placeOf(chatId, isNew);
    if (chatId !== undefined && chatId !== this.chatId && place !== chatId) {
      // It was the first message of a thread that is not on the screen. The thread is empty again and in no list, so
      // what was typed there after it goes along.
      text = joined(text, this.keptText(chatId));
      pictures = [...pictures, ...(this.pictures.get(chatId) ?? [])];
      this.keepText(chatId, "");
      this.pictures.delete(chatId);
    }
    // With no chat open, the one it starts opens next. All new threads have one place.
    if (this.chatId === undefined || chatId === this.chatId || place === this.place) {
      if (text) this.set((typed) => joined(text, typed));
      return pictures;
    }
    if (text) this.keepText(place, joined(text, this.keptText(place)));
    this.pictures.set(place, [...pictures, ...(this.pictures.get(place) ?? [])]);
    return [];
  }

  /** The chat is deleted. A message of it may still come back. */
  forget(chatId: string): void {
    this.deleted.add(chatId);
    this.keepText(chatId, "");
    this.pictures.delete(chatId);
  }

  private keptText(place: string): string {
    const text = this.texts.get(place);
    if (text !== undefined) return text;
    try {
      return window.localStorage.getItem(KEPT + place) ?? "";
    } catch {
      return "";
    }
  }

  private keepText(place: string, text: string): void {
    this.texts.set(place, text);
    try {
      if (text) window.localStorage.setItem(KEPT + place, text);
      else window.localStorage.removeItem(KEPT + place);
    } catch {
      // No storage, or no room in it: the text stays in this window only.
    }
  }

  private show(text: string): boolean {
    if (text === this.text) return false;
    this.text = text;
    for (const follow of [...this.followers]) follow();
    return true;
  }
}

export function useDraftText(draft: DraftText): string {
  return useSyncExternalStore(draft.subscribe, draft.get, draft.get);
}

/** Keeps the draft with the chat on the screen, whichever page changed it, before the next paint. */
export function useOpenDraft(
  draft: DraftText,
  chat: ChatSession | undefined,
  attached: string[],
  setAttached: (pictures: string[]) => void,
): void {
  const chatId = chat?.id;
  const isNew = chat !== undefined && isUnsavedEmptySession(chat);
  useLayoutEffect(() => {
    const pictures = draft.open(chatId, isNew, attached);
    if (pictures) setAttached(pictures);
    // Only when the chat changes: what is attached is read then.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, chatId, isNew, setAttached]);
}
