/**
 * The "Before we start" list of Film setup (D0230), pure. The backend checks the pictures, clips and music models
 * and the fit (`LeadReady`); the line about the lead's own chat model is worked out here, from what is loaded and
 * installed. A stop on any line keeps Start off.
 */
import type { LeadReady, LeadReadyLine } from "../../../api/storyboardLead";

export type ReadyLevel = "ok" | "warn" | "stop" | "info";

export interface ChatModelFacts {
  /** The loaded chat model's name, or null. */
  loaded: string | null;
  /** False when the loaded model is known not to call tools; null when unknown. */
  supportsTools: boolean | null;
  contextTokens: number | null;
  /** How many chat models are installed. */
  installed: number;
}

export interface ReadyRow {
  id: "lead" | "context" | LeadReadyLine["id"] | "rest";
  level: ReadyLevel;
  code: string;
  line?: LeadReadyLine;
}

export const MIN_CONTEXT_TOKENS = 16000;

export function leadRow(chat: ChatModelFacts, toolsAnyway: boolean): ReadyRow {
  if (!chat.loaded) return { id: "lead", level: "stop", code: chat.installed > 0 ? "not-loaded" : "none-installed" };
  if (chat.supportsTools === false && !toolsAnyway) return { id: "lead", level: "stop", code: "no-tools" };
  return { id: "lead", level: chat.supportsTools === false ? "warn" : "ok", code: chat.supportsTools === false ? "tools-anyway" : "ok" };
}

export function readyRows(ready: LeadReady | null, chat: ChatModelFacts, toolsAnyway: boolean): ReadyRow[] {
  const rows: ReadyRow[] = [leadRow(chat, toolsAnyway)];
  if (chat.loaded && chat.contextTokens !== null && chat.contextTokens < MIN_CONTEXT_TOKENS) {
    rows.push({ id: "context", level: "warn", code: "small" });
  }
  for (const line of ready?.lines ?? []) rows.push({ id: line.id, level: line.level, code: line.code, line });
  rows.push({ id: "rest", level: "info", code: "rest" });
  return rows;
}

export function canStart(rows: ReadyRow[], ready: LeadReady | null): boolean {
  return ready !== null && !rows.some((row) => row.level === "stop");
}

/** The sizes always in view, and the ones behind "More sizes". */
export const MAIN_SIZES = ["720p", "1080p", "2160p"] as const;
export const MORE_SIZES = ["480p", "1440p"] as const;
