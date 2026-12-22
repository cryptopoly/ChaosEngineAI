/**
 * The replies this window streams. Each has its own stream, its own Stop and the model load it may start with, so what
 * happens to one chat's reply never touches another chat's.
 */
import { cancelChatGeneration, cancelModelLoad } from "../../api";

/** How long Stop waits for the backend to say which reply a retried message keeps. */
export const RETRY_STOP_MS = 1000;

export interface ChatTurn {
  /** Null until the backend has made the chat. */
  sessionId: string | null;
  retry: boolean;
  /** The reply's stream, once it is asked for. */
  stream: AbortController | null;
  /** The message being sent has started a model load. There is no reply to stop yet, so Stop ends the load. */
  loading: boolean;
  stopping: boolean;
}

export class ChatTurns {
  private running: ChatTurn[] = [];

  /** ``changed`` gets the chats that have a turn, whenever that changes. */
  constructor(private readonly changed: (sessionIds: string[]) => void) {}

  begin(sessionId: string | null, retry: boolean): ChatTurn {
    const turn: ChatTurn = { sessionId, retry, stream: null, loading: false, stopping: false };
    this.running.push(turn);
    this.tell();
    return turn;
  }

  /** The chat of a turn that began without one. */
  setSession(turn: ChatTurn, sessionId: string): void {
    turn.sessionId = sessionId;
    this.tell();
  }

  end(turn: ChatTurn): void {
    if (!this.running.includes(turn)) return;
    this.running = this.running.filter((item) => item !== turn);
    this.tell();
  }

  /** Stop the reply of this chat. True when this window streams it, or is about to. */
  stop(sessionId: string): boolean {
    const turn = this.running.find((item) => item.sessionId === sessionId);
    const stream = turn?.stream;
    // A retried message keeps its old reply unless the new one has words, and the backend knows whether it has: its last
    // event is waited for, a moment at most. A second click on Stop does not wait.
    const waits = Boolean(turn?.retry && stream && !turn.stopping);
    // The backend stops writing. It may be done already, or out of reach: then the end of the stream is enough.
    void cancelChatGeneration(sessionId).catch(() => {
      if (waits) stream?.abort();
    });
    if (!turn) return false;
    turn.stopping = true;
    if (turn.loading) void cancelModelLoad().catch(() => undefined); // the load's own answer says what happened
    if (waits) {
      setTimeout(() => stream?.abort(), RETRY_STOP_MS);
      return true;
    }
    stream?.abort();
    this.end(turn);
    return true;
  }

  private tell(): void {
    this.changed([...new Set(this.running.flatMap((turn) => turn.sessionId ?? []))]);
  }
}

/** The reply of the open chat has just ended: it was the busy one and is no more, whether or not another one is now. */
export function replyEnded(wasBusy: string | null, busyNow: string | null, openId: string): boolean {
  return wasBusy === openId && busyNow !== openId;
}

/** The chat whose turn the page shows as running, and which its Stop button stops: the open one's before any other. */
export function shownBusyChat(busyIds: string[], openId: string | undefined, detachedId: string | undefined): string | null {
  if (openId !== undefined && busyIds.includes(openId)) return openId;
  return detachedId ?? busyIds[0] ?? null;
}
