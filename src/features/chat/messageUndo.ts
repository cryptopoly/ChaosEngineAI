import type { ChatMessage } from "../../types";

/** Where ``wanted`` is, or -1. One that never reached the backend has no id, and is the same object while it is shown. */
export function placeOf(messages: ChatMessage[], wanted: ChatMessage): number {
  return messages.findIndex((m) => m === wanted || (m.id !== undefined && m.id === wanted.id));
}

/**
 * Undo of a deleted message in the messages a window shows: ``message`` goes after the nearest of those that were
 * before it (``earlier``) that is still there. Nothing changes when it is there already.
 */
export function putMessageBack(messages: ChatMessage[], message: ChatMessage, earlier: ChatMessage[]): ChatMessage[] {
  if (placeOf(messages, message) >= 0) return messages;
  const at = Math.max(-1, ...earlier.map((wanted) => placeOf(messages, wanted))) + 1;
  return [...messages.slice(0, at), message, ...messages.slice(at)];
}
