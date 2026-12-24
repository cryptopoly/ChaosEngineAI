/**
 * Optimistic chat-turn state mutations.
 *
 * Three helpers pulled out of ``useChat`` so the streaming hook can stay
 * focused on the network/abort/SSE machinery. Each takes a workspace
 * setter and produces an updater that:
 *
 * * ``appendOptimisticTurn`` — push a user message + an empty assistant
 *   message in ``prompt_eval`` phase. Renders before the first SSE event
 *   so the typing indicator shows immediately on send. A retry passes the
 *   messages before it, which is all that stays on screen meanwhile.
 * * ``replaceOptimisticAssistant`` — fill the empty assistant turn with
 *   the final text once the stream completes. Falls back to appending a
 *   fresh user/assistant pair if the optimistic turn was already
 *   replaced (e.g. a parallel render swept it).
 * * ``rollbackOptimisticTurn`` — drop the empty optimistic pair when
 *   the stream errors before producing any text.
 *
 * The pair is found by the message's id, which the backend uses too (the
 * reply's is the same with ``-reply``).
 *
 * Extracted from ``src/hooks/useChat.ts`` as part of the v0.8.0 Phase
 * 2c-4 refactor. The hook now thin-wraps each one.
 */

import type { Dispatch, SetStateAction } from "react";
import type { ChatMessage, ChatSession, WorkspaceData } from "../../types";
import { titleFromPrompt } from "../../utils/chat";


type WorkspaceSetter = Dispatch<SetStateAction<WorkspaceData>>;


/** An id for a new message. Not ``crypto.randomUUID``, which a page opened over plain http from another computer lacks. */
export function newMessageId(): string {
  const random = crypto.getRandomValues(new Uint32Array(3));
  return `${Date.now().toString(36)}-${Array.from(random, (part) => part.toString(36)).join("")}`;
}


/** Without pictures a message has no ``images`` at all, as the backend saves it. */
function withPictures(images: string[] | undefined): Pick<ChatMessage, "images"> {
  return images?.length ? { images } : {};
}


export function appendOptimisticTurn(
  setWorkspace: WorkspaceSetter,
  sessionId: string,
  prompt: string,
  messageId: string,
  before?: ChatMessage[],
  images?: string[],
): void {
  const updatedAt = new Date().toLocaleString();
  setWorkspace((current) => ({
    ...current,
    chatSessions: current.chatSessions.map((session) =>
      session.id === sessionId
        ? {
            ...session,
            // The first message names the thread at once (the backend does the same when the turn starts), so a
            // running thread is not listed as "New chat" until its reply ends.
            title: isUntitledFirstTurn(session)
              ? titleFromPrompt(prompt, current.chatSessions, session.id)
              : session.title,
            updatedAt,
            messages: [
              ...(before ?? session.messages),
              { id: messageId, role: "user" as const, text: prompt, metrics: null, createdAt: Date.now(), ...withPictures(images) },
              {
                id: `${messageId}-reply`,
                role: "assistant" as const,
                text: "",
                reasoning: "",
                reasoningDone: true,
                metrics: null,
                // Phase 2.0: start in prompt_eval so the indicator shows
                // immediately on send, before backend's first SSE phase
                // event arrives. Cleared by onDone via the session refresh.
                streamPhase: "prompt_eval",
              },
            ],
          }
        : session,
    ),
  }));
}


/**
 * The thread-name field's text after the thread's title changes from ``previousTitle`` to ``nextTitle`` (the first
 * message names a new chat): an untouched draft follows the title, one the person is editing stays as typed.
 */
export function followTitle(draft: string, previousTitle: string, nextTitle: string): string {
  return draft === previousTitle ? nextTitle : draft;
}


function isUntitledFirstTurn(session: ChatSession): boolean {
  return (session.title ?? "").trim() === "New chat" && !session.unread && !session.messages.some((m) => m.role === "user");
}


/** The last two messages are this turn's, and nothing was written of its reply yet. */
function endsWithEmptyTurn(messages: ChatMessage[], messageId: string): boolean {
  const last = messages[messages.length - 1];
  return last?.role === "assistant" && !last.text && !last.metrics && messages[messages.length - 2]?.id === messageId;
}


/** For a message the backend never got: its two bubbles have no id, since no thread but this one has them. */
export function replaceOptimisticAssistant(
  setWorkspace: WorkspaceSetter,
  sessionId: string,
  prompt: string,
  messageId: string,
  text: string,
  images?: string[],
): void {
  const updatedAt = new Date().toLocaleString();
  setWorkspace((current) => ({
    ...current,
    chatSessions: current.chatSessions.map((session) => {
      if (session.id !== sessionId) return session;
      const before = endsWithEmptyTurn(session.messages, messageId) ? session.messages.slice(0, -2) : session.messages;
      const messages: ChatMessage[] = [
        ...before,
        { role: "user", text: prompt, metrics: null, createdAt: Date.now(), ...withPictures(images) },
        { role: "assistant", text, metrics: null },
      ];
      return { ...session, updatedAt, messages };
    }),
  }));
}


export function rollbackOptimisticTurn(
  setWorkspace: WorkspaceSetter,
  sessionId: string,
  messageId: string,
): void {
  setWorkspace((current) => ({
    ...current,
    chatSessions: current.chatSessions.map((session) =>
      session.id === sessionId && endsWithEmptyTurn(session.messages, messageId)
        ? { ...session, messages: session.messages.slice(0, -2) }
        : session,
    ),
  }));
}


export function mergeSessionMetadata(
  session: ChatSession,
  patch: Partial<ChatSession>,
): ChatSession {
  return { ...session, ...patch };
}
