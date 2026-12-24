/** The answer to a message when the backend cannot be reached and could not be started: it stands in the thread in the
 * place of a reply. */
import type { TFunction } from "i18next";
import type { ChatSession, ChatThinkingMode, LaunchPreferences } from "../../types";
import type { TurnModel } from "./turnPayload";

export function offlineReplyText(startupError: string | null, t: TFunction<"chat">): string {
  return startupError
    ? t("replyFailed.offlineNotStarted", {
      defaultValue: "The backend is not answering, so this message did not reach a model. It could not be restarted: {error}",
      error: startupError,
    })
    : t("replyFailed.offline", {
      defaultValue: "The backend is not answering, so this message did not reach a model. Send it again when the notice at the top of the page has cleared.",
    });
}

/** A chat that only this window has, for a message sent while there was none. */
export function offlineChat({ title, prompt, images, reply, model, thinkingMode, cacheLabel, launch }: {
  title: string;
  prompt: string;
  images: string[];
  reply: string;
  model: TurnModel | null;
  thinkingMode: ChatThinkingMode;
  cacheLabel: string;
  launch: LaunchPreferences;
}): ChatSession {
  return {
    id: `local-${Date.now()}`,
    title,
    updatedAt: new Date().toLocaleString(),
    model: model?.modelName ?? "Choose a model",
    modelRef: model?.modelRef ?? null,
    canonicalRepo: model?.canonicalRepo ?? null,
    modelSource: model?.source ?? "catalog",
    modelPath: model?.path ?? null,
    modelBackend: model?.backend ?? "auto",
    thinkingMode,
    cacheLabel,
    cacheStrategy: launch.cacheStrategy,
    cacheBits: launch.cacheBits,
    fp16Layers: launch.fp16Layers,
    fusedAttention: launch.fusedAttention,
    fitModelInMemory: launch.fitModelInMemory,
    contextTokens: launch.contextTokens,
    speculativeDecoding: launch.speculativeDecoding,
    dflashDraftModel: null,
    treeBudget: launch.treeBudget,
    messages: [
      { role: "user", text: prompt, metrics: null, ...(images.length > 0 && { images }) },
      { role: "assistant", text: reply, metrics: null },
    ],
  };
}
