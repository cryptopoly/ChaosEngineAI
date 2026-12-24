/**
 * What each event of a reply's stream does to the page. The reply is the last message of its chat, which is found by its
 * id: it goes on there while another chat is open, and a chat that was deleted meanwhile stays gone.
 */
import type { Dispatch, SetStateAction } from "react";
import type { TFunction } from "i18next";
import type { StreamCallbacks } from "../../api";
import type { ChatMessage, ChatSession, WorkspaceData } from "../../types";
import { syncRuntime, upsertSession } from "../../utils";
import { applyToolProgress, upsertPlan, upsertToolCall } from "./studioChat";

type SetWorkspace = Dispatch<SetStateAction<WorkspaceData>>;

/** Change the reply at the end of a chat, or take it away (null). Every other message and chat stays the same object,
 * so a word renders its own message only (PF-7). */
export function patchLastAssistant(
  setWorkspace: SetWorkspace, chatId: string, patch: (reply: ChatMessage) => ChatMessage | null,
): void {
  setWorkspace((current) => ({
    ...current,
    chatSessions: current.chatSessions.map((chat) => {
      const last = chat.messages[chat.messages.length - 1];
      if (chat.id !== chatId || last?.role !== "assistant") return chat;
      const reply = patch(last);
      return { ...chat, messages: [...chat.messages.slice(0, -1), ...(reply ? [reply] : [])] };
    }),
  }));
}

/**
 * The sentence the error banner shows when a message fails. A request that never reached the backend surfaces as the
 * browser's own words ("Failed to fetch" in Chromium, "Load failed" in WebKit, "NetworkError when attempting to fetch
 * resource" in Firefox), which say nothing to a user.
 */
export function turnErrorText(detail: string, t: TFunction<"chat">): string {
  if (/failed to fetch|load failed|networkerror/i.test(detail)) {
    return t("replyFailed.notSent", {
      defaultValue: "The backend is not answering, so the message was not sent. Send it again when the app has reconnected.",
    });
  }
  if (detail.includes('"badPicture"')) {
    return t("chatContent.badPicture", {
      defaultValue: "The message was not sent, because an attached picture cannot be used. It must be a PNG, JPEG, WebP, GIF or BMP picture of at most 10 MB.",
    });
  }
  return t("replyFailed.other", { defaultValue: "Chat error: {detail}", detail });
}

export interface ReplyPage {
  chatId: string;
  setWorkspace: SetWorkspace;
  setError: (text: string | null) => void;
  t: TFunction<"chat">;
  /** Retry: the new reply ended without words, and the thread is as it was again. */
  onNoWords: (() => void) | undefined;
  /** The backend did not take the message. */
  onRefused: () => void;
  /** The engine of this model ended by itself. */
  onModelStopped: (name: string) => void;
  /** The reply is whole, and this is its saved chat. */
  onSaved: (chat: ChatSession) => void;
}

export function streamHandlers({
  chatId, setWorkspace, setError, t, onNoWords, onRefused, onModelStopped, onSaved,
}: ReplyPage): Required<StreamCallbacks> {
  const patch = (change: (reply: ChatMessage) => ChatMessage | null) => patchLastAssistant(setWorkspace, chatId, change);
  /** The backend's copy in the place of the shown one. */
  const withSaved = (chats: ChatSession[], saved: ChatSession) => (
    chats.some((chat) => chat.id === chatId) ? upsertSession(chats, saved) : chats
  );
  let hasWords = false;

  /** The reply ends without the backend's saved copy: what there is of it is marked as cut, and a bubble that is still
   * empty goes. The user's message stays. A retry without words leaves the thread as it was. */
  const endReply = (cut: NonNullable<ChatMessage["cut"]>) => {
    if (onNoWords && !hasWords) onNoWords();
    else patch((reply) => (
      reply.text || reply.reasoning || reply.toolCalls?.length || reply.studioPlans?.length ? { ...reply, cut } : null
    ));
  };

  return {
    onToken: (token) => {
      hasWords ||= Boolean(token.trim());
      patch((reply) => ({ ...reply, text: reply.text + token }));
    },
    onReasoning: (text) => patch((reply) => ({ ...reply, reasoning: `${reply.reasoning ?? ""}${text}`, reasoningDone: false })),
    onReasoningDone: () => patch((reply) => ({ ...reply, reasoningDone: true })),
    onTokenLogprobs: (entries) => {
      if (entries.length > 0) patch((reply) => ({ ...reply, tokenLogprobs: [...(reply.tokenLogprobs ?? []), ...entries] }));
    },
    onPhase: (streamPhase) => patch((reply) => ({ ...reply, streamPhase })),
    onAdvice: (busyAdvice) => patch((reply) => ({ ...reply, busyAdvice })),
    // Notices above the reply, which goes on: the person decides whether to stop it.
    onPanic: (panic) => patch((reply) => ({ ...reply, panic })),
    onThermalWarning: (thermalWarning) => patch((reply) => ({ ...reply, thermalWarning })),
    onToolCallStart: (call) => patch((reply) => ({ ...reply, toolCalls: upsertToolCall(reply.toolCalls, call) })),
    onToolCallProgress: (progress) => patch((reply) => ({ ...reply, toolCalls: applyToolProgress(reply.toolCalls, progress) })),
    onToolCallResult: (call) => patch((reply) => ({ ...reply, toolCalls: upsertToolCall(reply.toolCalls, call) })),
    onStudioPlan: (plan) => patch((reply) => ({ ...reply, studioPlans: upsertPlan(reply.studioPlans, plan) })),
    onStudioPlanResolved: (plan) => patch((reply) => ({ ...reply, studioPlans: upsertPlan(reply.studioPlans, plan) })),
    onDone: ({ session, runtime }) => {
      setWorkspace((current) => syncRuntime({ ...current, chatSessions: withSaved(current.chatSessions, session) }, runtime));
      onSaved(session);
    },
    onNotSaved: () => setError(t("replyFailed.notSaved", {
      defaultValue: "Your chats cannot be saved. The disk may be full. Free some space before you close the app.",
    })),
    // Stopped by the user (the Stop button, or the backend saying so): not an error.
    onCancelled: () => endReply({ reason: "stopped" }),
    onError: (detail, { kind, modelStopped, session, runtime }) => {
      if (kind === "refused") {
        setError(turnErrorText(detail, t));
        onRefused();
        return;
      }
      if (modelStopped) onModelStopped(modelStopped);
      else if (kind === "silent") setError(t("replyFailed.silent", {
        defaultValue: "Nothing came from the model for a long time, so the reply was ended.",
      }));
      else if (kind === "cut") setError(t("replyFailed.cut", {
        defaultValue: "The connection to the backend closed before the reply was finished.",
      }));
      else setError(turnErrorText(detail, t));
      if (session) setWorkspace((current) => ({ ...current, chatSessions: withSaved(current.chatSessions, session) }));
      else endReply({ reason: "failed" });
      if (runtime) setWorkspace((current) => syncRuntime(current, runtime));
    },
  };
}
