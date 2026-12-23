/**
 * PF-5: the backend lists the chats without their messages. Those of the open chat are read here, when it is opened
 * and each time the list says that it changed; those of the others are only searched, in the backend.
 */
import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { getChat, searchChats } from "../../api";
import type { ChatSession, WorkspaceData } from "../../types";
import { isBehind, mergeReadSession } from "../../utils/chat";

const RETRY_MS = 5000;
const TYPING_PAUSE_MS = 200;

/** Reads a chat until it is there; returns what ends that. */
export function readChat(id: string, onRead: (chat: ChatSession) => void, read: typeof getChat = getChat): () => void {
  let over = false;
  let again: ReturnType<typeof setTimeout> | undefined;
  const ask = () => {
    read(id).then(
      (chat) => { if (!over) onRead(chat); },
      () => { if (!over) again = setTimeout(ask, RETRY_MS); },
    );
  };
  ask();
  return () => {
    over = true;
    clearTimeout(again);
  };
}

export function useOpenChatMessages(
  chat: ChatSession | undefined,
  backendOnline: boolean,
  setWorkspace: Dispatch<SetStateAction<WorkspaceData>>,
): void {
  const id = chat && backendOnline && isBehind(chat) ? chat.id : null;
  const rev = chat?.rev;
  useEffect(() => {
    if (!id) return undefined;
    return readChat(id, (saved) => setWorkspace((current) => ({
      ...current,
      chatSessions: mergeReadSession(current.chatSessions, saved),
    })));
  }, [id, rev, setWorkspace]);
}

/** The ids of the chats that the backend finds for `query`; null until it has answered. None when it cannot be asked:
 * the titles and the messages that are here are searched anyway. */
export function useChatSearch(query: string): ReadonlySet<string> | null {
  const [found, setFound] = useState<{ words: string; ids: ReadonlySet<string> } | null>(null);
  const words = query.trim();
  useEffect(() => {
    if (!words) return undefined;
    let over = false;
    const answer = (ids: string[]) => { if (!over) setFound({ words, ids: new Set(ids) }); };
    const timer = setTimeout(() => void searchChats(words).then(answer, () => answer([])), TYPING_PAUSE_MS);
    return () => {
      over = true;
      clearTimeout(timer);
    };
  }, [words]);
  return found?.words === words ? found.ids : null;
}
