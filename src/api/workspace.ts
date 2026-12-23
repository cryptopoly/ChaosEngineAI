/**
 * The workspace, which the app reads every few seconds.
 *
 * PF-5: with every chat's messages and the whole model list one answer was 6 MB at 200 chats. So the request says what
 * this window has (a number the backend gave with the last answer) and the answer holds the rest: the chats that
 * changed, without their messages, and the long lists that changed. What it leaves out is filled in here, so a caller
 * gets the whole workspace. A chat's messages are read by `getChat` when it is opened.
 */

import { fetchJson } from "./index";
import type { ChatSession, WorkspaceData } from "../types";

type LongLists = Pick<WorkspaceData, "featuredModels" | "library" | "benchmarks">;

type WorkspaceAnswer = Omit<WorkspaceData, "chatSessions" | keyof LongLists> & Partial<LongLists> & {
  /** All of them with their messages, from a backend that does not know the short answer. */
  chatSessions?: ChatSession[];
  /** What this window has with this answer: `<run>-<number>`. */
  known?: string;
  chatIds?: string[];
  chatRows?: Omit<ChatSession, "messages">[];
};

interface Seen {
  known: string;
  lists: Partial<LongLists>;
  chatIds: string[];
  chats: Map<string, ChatSession>;
}

let seen: Seen = { known: "new", lists: {}, chatIds: [], chats: new Map() };

function listedChat(row: Omit<ChatSession, "messages">): ChatSession {
  return row.messageCount ? { ...row, messages: [], unread: true } : { ...row, messages: [], shownRev: row.rev };
}

function remember(asked: string, known: string, answer: Partial<LongLists>, chatIds: string[] | undefined, rows: ChatSession[]) {
  const [run, count] = known.split("-");
  const everything = asked.split("-")[0] !== run; // the backend started again, or was never asked before
  const [seenRun, seenCount] = seen.known.split("-");
  if (!everything && (run !== seenRun || Number(count) < Number(seenCount))) return; // a later answer was here first
  const chats = new Map(everything ? [] : seen.chats);
  for (const chat of rows) chats.set(chat.id, chat);
  const { featuredModels, library, benchmarks } = answer;
  const lists = everything ? {} : { ...seen.lists };
  if (featuredModels) lists.featuredModels = featuredModels;
  if (library) lists.library = library;
  if (benchmarks) lists.benchmarks = benchmarks;
  seen = { known, lists, chatIds: chatIds ?? seen.chatIds, chats };
}

export async function getWorkspace(): Promise<WorkspaceData> {
  const asked = seen.known;
  const { known, chatIds, chatRows, ...answer } = await fetchJson<WorkspaceAnswer>("/api/workspace", 15000, {
    accept: `application/json;page=${asked}`,
  });
  if (known === undefined) return answer as WorkspaceData;
  remember(asked, known, answer, chatIds, (chatRows ?? []).map(listedChat));
  return {
    ...answer,
    ...(seen.lists as LongLists),
    chatSessions: answer.chatSessions ?? seen.chatIds.flatMap((id) => seen.chats.get(id) ?? []),
  };
}
