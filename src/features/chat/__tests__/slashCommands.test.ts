import { describe, it, expect, vi } from "vitest";
import { matchSlashCommands, SLASH_COMMANDS, type SlashCommandContext } from "../slashCommands";
import type { ChatSession } from "../../../types";

function makeContext(overrides: Partial<SlashCommandContext> = {}): SlashCommandContext {
  return {
    args: "",
    activeChat: undefined,
    loadedModelRef: undefined,
    enableTools: false,
    chatBusySessionId: null,
    onClearDraft: vi.fn(),
    onThinkingModeChange: vi.fn(),
    onToggleTools: vi.fn(),
    onOpenModelSelector: vi.fn(),
    onCancelGeneration: vi.fn(),
    activeThreadOptionKey: undefined,
    ...overrides,
  };
}

function makeChat(messages = [{ role: "user" as const, text: "hi" }]): ChatSession {
  return {
    id: "s1",
    title: "Test",
    updatedAt: "2026-05-01",
    cacheLabel: "f16",
    model: "Test/Model",
    messages,
  };
}

describe("matchSlashCommands", () => {
  it("returns empty when draft does not start with slash", () => {
    expect(matchSlashCommands("hello", makeContext())).toEqual([]);
  });

  it("returns empty when draft contains a newline", () => {
    expect(matchSlashCommands("/think\non", makeContext())).toEqual([]);
  });

  it("filters by command prefix", () => {
    const result = matchSlashCommands("/think", makeContext());
    const commands = result.map((c) => c.command);
    expect(commands).toContain("/think on");
    expect(commands).toContain("/think off");
  });

  it("hides /cancel when not generating", () => {
    const result = matchSlashCommands("/", makeContext({ chatBusySessionId: null }));
    expect(result.map((c) => c.command)).not.toContain("/cancel");
  });

  it("shows /cancel when generating", () => {
    const result = matchSlashCommands("/cancel", makeContext({ chatBusySessionId: "s1", activeChat: makeChat() }));
    expect(result.map((c) => c.command)).toContain("/cancel");
  });

  it("hides /cancel while only another chat's reply is written", () => {
    const result = matchSlashCommands("/cancel", makeContext({ chatBusySessionId: "s2", activeChat: makeChat() }));
    expect(result.map((c) => c.command)).not.toContain("/cancel");
  });

  it("hides /export when no messages", () => {
    const result = matchSlashCommands("/export", makeContext({ activeChat: undefined }));
    expect(result.map((c) => c.command)).not.toContain("/export md");
  });

  it("shows /export when messages exist", () => {
    const result = matchSlashCommands("/export", makeContext({ activeChat: makeChat() }));
    expect(result.map((c) => c.command)).toContain("/export md");
    expect(result.map((c) => c.command)).toContain("/export json");
    expect(result.map((c) => c.command)).toContain("/export txt");
  });
});

describe("slash command run", () => {
  const commandOf = (command: string) => SLASH_COMMANDS.find((cmd) => cmd.command === command)!;

  it("/clear calls onClearDraft and keeps draft", () => {
    const ctx = makeContext();
    const cmd = commandOf("/clear");
    const shouldClear = cmd.run(ctx);
    expect(ctx.onClearDraft).toHaveBeenCalledTimes(1);
    expect(shouldClear).toBe(false);
  });

  it("/think on calls onThinkingModeChange with 'auto'", () => {
    const ctx = makeContext();
    commandOf("/think on").run(ctx);
    expect(ctx.onThinkingModeChange).toHaveBeenCalledWith("auto");
  });

  it("/tools off disables tools", () => {
    const ctx = makeContext();
    commandOf("/tools off").run(ctx);
    expect(ctx.onToggleTools).toHaveBeenCalledWith(false);
  });

  it("/cancel calls onCancelGeneration", () => {
    const ctx = makeContext({ chatBusySessionId: "s1" });
    commandOf("/cancel").run(ctx);
    expect(ctx.onCancelGeneration).toHaveBeenCalled();
  });
});
