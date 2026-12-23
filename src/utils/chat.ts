import type { ChatMessage, ChatSession } from "../types";

export function upsertSession(sessions: ChatSession[], nextSession: ChatSession): ChatSession[] {
  return [nextSession, ...sessions.filter((session) => session.id !== nextSession.id)];
}

/** A reply is being written into this copy of the thread. Until it ends, the backend's copy is behind: it lacks the
 * reply, and during a retry it still has what the retry replaces. */
export function isStreaming(session: Pick<ChatSession, "messages">): boolean {
  const last = session.messages[session.messages.length - 1];
  return last?.role === "assistant" && Boolean(last.streamPhase) && !last.cut;
}

/** ``upsertSession`` for an answer that is not the end of a reply: the messages of a thread that streams stay. */
export function updateSessionCopy(sessions: ChatSession[], nextSession: ChatSession): ChatSession[] {
  const mine = sessions.find((session) => session.id === nextSession.id);
  return upsertSession(
    sessions,
    mine && isStreaming(mine) ? { ...nextSession, messages: mine.messages, unread: mine.unread } : nextSession,
  );
}

/**
 * What Retry on the message at ``index`` sends again: the message itself, or the one a reply answers, which is the one
 * before it. ``later``: how many messages after it go too. Null when there is nothing to send: the reply's question was
 * deleted, or the message is an earlier one of the user's.
 */
export function retryTurn(messages: ChatMessage[], index: number): { question: number; later: number } | null {
  const message = messages[index];
  const last = messages.length - 1;
  if (message?.role === "user") return index === last ? { question: index, later: 0 } : null;
  const before = messages[index - 1];
  if (message?.role !== "assistant" || before?.role !== "user") return null;
  // A reply's id is its question's with "-reply" after it. One of an earlier version has another, and goes by its place.
  if (message.id?.endsWith("-reply") && message.id !== `${before.id}-reply`) return null;
  return { question: index - 1, later: last - index };
}

function titleVariantPattern(baseTitle: string) {
  return new RegExp(`^${baseTitle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?: \\((\\d+)\\))?$`);
}

const TITLE_LEADING_PATTERNS = [
  /^(?:please\s+)+/i,
  /^(?:can|could|would|will)\s+you\s+/i,
  /^(?:can|could|would|will)\s+we\s+/i,
  /^i\s+(?:need|want|would\s+like)\s+(?:you\s+to\s+)?/i,
  /^help\s+me\s+/i,
  /^make\s+it\s+so\s+that\s+/i,
  /^tell\s+me\s+(?:about\s+)?(?:the\s+)?/i,
  /^show\s+me\s+(?:how\s+to\s+)?/i,
  /^give\s+me\s+/i,
];

function cleanPromptForTitle(prompt: string) {
  let text = prompt
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/https?:\/\/\S+/g, " ")
    .trim()
    .replace(/^[\s#>*\-\d.)]+/, "")
    .replace(/\s+/g, " ");
  if (!text) return "";

  text = text.split(/(?<=[.!?])\s+/, 1)[0] ?? text;
  let candidate = text.trim().replace(/^[\s"'`*_~:;,.!?()[\]{}]+|[\s"'`*_~:;,.!?()[\]{}]+$/g, "");
  for (let i = 0; i < 4; i += 1) {
    const previous = candidate;
    for (const pattern of TITLE_LEADING_PATTERNS) {
      candidate = candidate.replace(pattern, "").trim();
    }
    candidate = candidate.replace(/\s+please$/i, "").trim();
    if (candidate === previous) break;
  }
  return candidate.replace(/^[\s"'`*_~:;,.!?()[\]{}]+|[\s"'`*_~:;,.!?()[\]{}]+$/g, "");
}

export function isUnsavedEmptySession(session: Pick<ChatSession, "id" | "messages" | "documents" | "unread">) {
  return (
    session.id.startsWith("draft-") &&
    session.messages.length === 0 &&
    !session.unread &&
    (!session.documents || session.documents.length === 0)
  );
}

/** This window has all that the backend's copy has, and more after it: a message that is not saved yet, or a copy that
 * was made before the last reply was. */
function isAhead(mine: ChatSession, saved: ChatSession): boolean {
  return mine.messages.length > saved.messages.length && saved.messages.every((m, n) => m.id === mine.messages[n].id);
}

/** This window's copy stays: it is ahead, or a reply is being written into it. */
function staysHere(mine: ChatSession, saved: ChatSession): boolean {
  return isAhead(mine, saved) || (isStreaming(mine) && !isStreaming(saved));
}

function same(a: ChatSession, b: ChatSession): ChatSession {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]) as Set<keyof ChatSession>;
  return [...keys].every((key) => a[key] === b[key]) ? a : b;
}

/** A chat as the backend lists it, without its messages (`rev` is there), merged into this window's copy. Whether the
 * messages here are still right is found out when they are read again: `mergeReadSession`. */
function mergeListedSession(mine: ChatSession, listed: ChatSession): ChatSession {
  const saved = listed.messageCount ?? 0;
  if (isStreaming(mine) || mine.messages.length > saved) return { ...mine, rev: listed.rev };
  return {
    ...listed,
    messages: mine.messages,
    unread: (saved > 0 && (mine.unread || mine.messages.length === 0)) || undefined,
    shownRev: saved > 0 ? mine.shownRev : listed.rev,
  };
}

/** What this window added to a chat before its saved messages were read, after those. */
function withEarlier(saved: ChatMessage[], added: ChatMessage[]): ChatMessage[] {
  const from = added.length ? saved.findIndex((m) => m.id !== undefined && m.id === added[0].id) : -1;
  return [...(from < 0 ? saved : saved.slice(0, from)), ...added];
}

/** The chat's messages have to be read: they never were, or it changed since. */
export function isBehind(session: ChatSession): boolean {
  return Boolean(session.unread) || (session.rev !== session.shownRev && !isStreaming(session));
}

/** `saved`, a chat just read with its messages, in the place of this window's copy unless that one stays. */
export function mergeReadSession(sessions: ChatSession[], saved: ChatSession): ChatSession[] {
  return sessions.map((mine) => {
    if (mine.id !== saved.id) return mine;
    const whole = mine.unread ? { ...mine, messages: withEarlier(saved.messages, mine.messages), unread: undefined } : mine;
    if (staysHere(whole, saved)) return { ...whole, rev: saved.rev };
    // A message that did not change stays the same object, so it does not render again (PF-7).
    const messages = saved.messages.map((m, n) => (JSON.stringify(m) === JSON.stringify(mine.messages[n]) ? mine.messages[n] : m));
    return { ...saved, messages, shownRev: saved.rev };
  });
}

/**
 * The backend's threads merged into the window's. A thread that streams stays, and so does one that is ahead here.
 * So does a draft with no message yet: the backend makes its copy when Keep going is switched on or a file is
 * attached, with a default model, which must not replace the model picked here. Its files come from the backend.
 * A thread that did not change stays the same object, and so does the list (PF-7).
 */
export function mergeBackendSessions(
  local: ChatSession[],
  backend: ChatSession[],
  keepLocalOnly: (session: ChatSession) => boolean,
): ChatSession[] {
  const localById = new Map(local.map((session) => [session.id, session]));
  const merged = backend.map((session) => {
    const mine = localById.get(session.id);
    if (!mine) return session;
    const count = session.rev === undefined ? session.messages.length : session.messageCount ?? 0;
    if (session.id.startsWith("draft-") && count === 0 && mine.messages.length === 0) {
      return same(mine, { ...mine, documents: session.documents });
    }
    if (session.rev !== undefined) return same(mine, mergeListedSession(mine, session));
    return staysHere(mine, session) ? mine : session;
  });
  const backendIds = new Set(backend.map((session) => session.id));
  const all = [...merged, ...local.filter((session) => !backendIds.has(session.id) && keepLocalOnly(session))];
  return all.length === local.length && all.every((session, n) => session === local[n]) ? local : all;
}

export function uniqueSessionTitle(
  sessions: ChatSession[],
  baseTitle: string,
  excludeId?: string,
) {
  const base = baseTitle.trim() || "New chat";
  if (base === "New chat") return base;

  const pattern = titleVariantPattern(base);
  let highestSuffix = 0;
  for (const session of sessions) {
    if (excludeId && session.id === excludeId) continue;
    const match = pattern.exec((session.title ?? "").trim());
    if (!match) continue;
    highestSuffix = Math.max(highestSuffix, match[1] ? Number.parseInt(match[1], 10) : 1);
  }

  if (highestSuffix === 0) return base;
  return `${base} (${highestSuffix + 1})`;
}

export function sessionPreview(session: ChatSession) {
  return session.messages[session.messages.length - 1]?.text ?? "No messages yet";
}

export function sortSessions(sessions: ChatSession[]) {
  return [...sessions].sort((left, right) => {
    if (Boolean(left.pinned) !== Boolean(right.pinned)) {
      return left.pinned ? -1 : 1;
    }
    return 0;
  });
}

export function titleFromPrompt(prompt: string, sessions?: ChatSession[], excludeId?: string) {
  const words = cleanPromptForTitle(prompt).match(/[A-Za-z0-9][A-Za-z0-9+'’._/#-]*/g) ?? [];
  let baseTitle = words.slice(0, 6).join(" ").trim();
  if (baseTitle.length > 64) {
    baseTitle = baseTitle.slice(0, 64).replace(/\s+\S*$/, "") || baseTitle.slice(0, 64);
  }
  baseTitle = baseTitle.replace(/^[\s"'`*_~:;,.!?()[\]{}]+|[\s"'`*_~:;,.!?()[\]{}]+$/g, "") || "New chat";
  if (baseTitle === baseTitle.toLowerCase()) {
    baseTitle = baseTitle.charAt(0).toUpperCase() + baseTitle.slice(1);
  }
  if (!sessions) return baseTitle;
  return uniqueSessionTitle(sessions, baseTitle, excludeId);
}
