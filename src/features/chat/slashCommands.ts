import i18next from "i18next";
import type { ChatSession, ChatThinkingMode } from "../../types";
import { downloadExport, type ExportFormat } from "./exportThread";

export interface SlashCommand {
  /** Primary command string, e.g. "/clear" or "/think on" */
  command: string;
  /** Short description shown in the menu */
  description: string;
  /** Returns true when this command can run with the given args + context */
  isAvailable: (ctx: SlashCommandContext) => boolean;
  /** Execute the command. Returns true if the draft text should be cleared after running. */
  run: (ctx: SlashCommandContext) => boolean;
}

export interface SlashCommandContext {
  args: string;
  activeChat: ChatSession | undefined;
  loadedModelRef: string | undefined;
  enableTools: boolean;
  chatBusySessionId: string | null;
  onClearDraft: () => void;
  onThinkingModeChange: (mode: ChatThinkingMode) => void;
  onToggleTools: (enabled: boolean) => void;
  onOpenModelSelector: (action: "chat" | "server" | "thread", preselectedKey?: string) => void;
  onCancelGeneration: () => void;
  activeThreadOptionKey?: string;
}

const hasWholeThread = ({ activeChat }: SlashCommandContext) => (
  Boolean(activeChat && activeChat.messages.length > 0 && !activeChat.unread)
);

export const SLASH_COMMANDS: SlashCommand[] = [
  {
    command: "/clear",
    get description() {
      return i18next.t("chat:slashCommands.clear", { defaultValue: "Clear the draft message and any pending images" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onClearDraft();
      return false;
    },
  },
  {
    command: "/think on",
    get description() {
      return i18next.t("chat:slashCommands.thinkOn", { defaultValue: "Use the model's default reasoning behavior" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onThinkingModeChange("auto");
      return true;
    },
  },
  {
    command: "/think off",
    get description() {
      return i18next.t("chat:slashCommands.thinkOff", { defaultValue: "Bias the thread toward direct answers (no thinking)" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onThinkingModeChange("off");
      return true;
    },
  },
  {
    command: "/tools on",
    get description() {
      return i18next.t("chat:slashCommands.toolsOn", { defaultValue: "Enable agent tools (web search, code, calculator, file reader)" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onToggleTools(true);
      return true;
    },
  },
  {
    command: "/tools off",
    get description() {
      return i18next.t("chat:slashCommands.toolsOff", { defaultValue: "Disable agent tools for this thread" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onToggleTools(false);
      return true;
    },
  },
  {
    command: "/model",
    get description() {
      return i18next.t("chat:slashCommands.model", { defaultValue: "Open the model selector" });
    },
    isAvailable: () => true,
    run: (ctx) => {
      ctx.onOpenModelSelector("chat", ctx.activeThreadOptionKey);
      return true;
    },
  },
  {
    command: "/cancel",
    get description() {
      return i18next.t("chat:slashCommands.cancel", { defaultValue: "Stop the current generation" });
    },
    isAvailable: (ctx) => ctx.chatBusySessionId !== null && ctx.chatBusySessionId === ctx.activeChat?.id,
    run: (ctx) => {
      ctx.onCancelGeneration();
      return true;
    },
  },
  {
    command: "/export md",
    get description() {
      return i18next.t("chat:slashCommands.exportMd", { defaultValue: "Export this thread as Markdown" });
    },
    isAvailable: hasWholeThread,
    run: (ctx) => {
      if (ctx.activeChat) downloadExport(ctx.activeChat, "md");
      return true;
    },
  },
  {
    command: "/export json",
    get description() {
      return i18next.t("chat:slashCommands.exportJson", { defaultValue: "Export this thread as JSON" });
    },
    isAvailable: hasWholeThread,
    run: (ctx) => {
      if (ctx.activeChat) downloadExport(ctx.activeChat, "json");
      return true;
    },
  },
  {
    command: "/export txt",
    get description() {
      return i18next.t("chat:slashCommands.exportTxt", { defaultValue: "Export this thread as plain text" });
    },
    isAvailable: hasWholeThread,
    run: (ctx) => {
      if (ctx.activeChat) downloadExport(ctx.activeChat, "txt");
      return true;
    },
  },
];

/**
 * If the draft is a slash command (starts with "/" and contains no newline),
 * return the matching commands ranked by prefix match.  Returns an empty
 * array when the draft is not a slash command.
 */
export function matchSlashCommands(draft: string, ctx: SlashCommandContext): SlashCommand[] {
  if (!draft.startsWith("/")) return [];
  if (draft.includes("\n")) return [];
  const lower = draft.toLowerCase().trim();
  return SLASH_COMMANDS.filter((cmd) => {
    if (!cmd.isAvailable(ctx)) return false;
    return cmd.command.startsWith(lower) || lower.startsWith(cmd.command);
  });
}

export type { ExportFormat };
