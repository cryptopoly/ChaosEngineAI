/** The quiet lines under a reply that the token limit cut off, or whose context did not hold the whole chat. */
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type { ChatMessage } from "../../types";

/** An engine that ends at the end of its context stops up to a few tokens before it. */
const CONTEXT_END = 16;

export function replyNotes({ cut, metrics, text, reasoning }: ChatMessage, t: TFunction<"chat">, language: string): string[] {
  if (!metrics) return [];
  const written = (value: number) => value.toLocaleString(language);
  const { promptTokens = 0, completionTokens = 0, leftOutMessages, leftOutPictures } = metrics;
  const context = metrics.contextTokens ?? 0;
  const longer = context > 0 && promptTokens > context;
  const notes: string[] = [];
  if (metrics.finishReason === "length" && !cut) { // a cut reply has its own mark
    const total = written(completionTokens);
    if (!text.trim() && reasoning?.trim()) {
      notes.push(t("chatContent.cutThinking", {
        defaultValue: "No answer: the thinking used up the limit of {total} tokens. Raise Max tokens or turn Thinking off.",
        total,
      }));
    } else if (!longer && context > 0 && promptTokens + completionTokens >= context - CONTEXT_END) {
      notes.push(t("chatContent.cutContextFull", {
        defaultValue: "Cut off: the context of {total} tokens is full. A larger context or a new chat helps.",
        total: written(context),
      }));
    } else {
      notes.push(t("chatContent.cutAtLimit", {
        defaultValue: "Cut off at the limit of {total} tokens. Raise Max tokens for longer replies.",
        total,
      }));
    }
  }
  if (longer) {
    notes.push(t("chatContent.longerThanContext", {
      defaultValue: "This was longer than the loaded context ({used} of {total} tokens). It needs more memory than planned, and the answer can miss parts. A larger context helps.",
      used: written(promptTokens),
      total: written(context),
    }));
  }
  if (leftOutMessages) {
    notes.push(t("chatContent.leftOut", {
      count: leftOutMessages,
      defaultValue: "{count, plural, one {The context is full, so the model did not get 1 earlier message. A larger context or a new chat helps.} other {The context is full, so the model did not get {total} earlier messages. A larger context or a new chat helps.}}",
      total: written(leftOutMessages),
    }));
  }
  if (leftOutPictures) {
    notes.push(t("chatContent.leftOutPictures", {
      count: leftOutPictures,
      defaultValue: "{count, plural, one {The model did not get 1 earlier picture: it does not fit the context, or this model cannot see pictures.} other {The model did not get {total} earlier pictures: they do not fit the context, or this model cannot see pictures.}}",
      total: written(leftOutPictures),
    }));
  }
  if (metrics.documentsCut === "all") {
    notes.push(t("chatContent.documentsNamed", {
      defaultValue: "There was no room for the text of the documents, so the model got only their names. A larger context helps.",
    }));
  } else if (metrics.documentsCut) {
    notes.push(t("chatContent.documentsCut", {
      defaultValue: "The documents do not fit the context whole, so the model got only a part of them. A larger context helps.",
    }));
  }
  return notes;
}

export function ReplyNotes({ message }: { message: ChatMessage }) {
  const { t, i18n } = useTranslation("chat");
  return <>{replyNotes(message, t, i18n.language).map((note) => <small key={note} className="message-meta reply-note">{note}</small>)}</>;
}
