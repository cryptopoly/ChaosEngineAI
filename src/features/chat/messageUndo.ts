import type { ChatMessage } from "../../types";

/**
 * Undo of a deleted message in the messages a window shows: ``message`` goes after the nearest of those that were
 * before it (``earlier``) that is still there. Nothing changes when it is there already.
 */
export function putMessageBack(messages: ChatMessage[], message: ChatMessage, earlier: ChatMessage[]): ChatMessage[] {
  // One that never reached the backend has no id, and is the same object for as long as it is shown.
  const place = (wanted: ChatMessage) => messages.findIndex((m) => m === wanted || (m.id !== undefined && m.id === wanted.id));
  if (place(message) >= 0) return messages;
  const at = Math.max(-1, ...earlier.map(place)) + 1;
  return [...messages.slice(0, at), message, ...messages.slice(at)];
}
