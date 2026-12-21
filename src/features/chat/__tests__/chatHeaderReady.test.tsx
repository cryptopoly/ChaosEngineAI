import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ChatHeader, type ChatHeaderProps } from "../ChatHeader";
import { ChatModelControl, threadRuntimeSummary, type ChatModelControlProps } from "../ChatModelControl";
import type { ChatSession } from "../../../types";

// FU-450: with no thread and no model loaded, both refs are undefined and used to compare equal, so a first
// launch showed a green "Ready" mark beside "Select Model". D0177 moved the model, and that mark, from the thread
// header to the composer row.
const noop = () => undefined;
const props = (over: Partial<ChatModelControlProps>): ChatModelControlProps => ({
  activeChat: undefined,
  activeThreadOptionKey: undefined,
  loadedModelRef: undefined,
  serverLoading: null,
  modelBusyLabel: null,
  busy: false,
  warmModels: [],
  oneTurnOverride: null,
  onOneTurnOverrideChange: noop,
  onOpenModelSelector: noop,
  onLoadModel: noop,
  onUnloadModel: noop,
  ...over,
});
const chat = { id: "s1", title: "A thread", modelRef: "org/model", model: "Model", messages: [] } as unknown as ChatSession;

describe("ChatModelControl ready mark", () => {
  it("is not shown when nothing is loaded and there is no thread", () => {
    const html = renderToStaticMarkup(<ChatModelControl {...props({})} />);
    expect(html).not.toContain("composer-model__dot--ready");
    expect(html).toContain("Select Model");
    expect(html).not.toContain("composer-model__load");
  });

  it("is shown when the thread's model is the loaded one", () => {
    const html = renderToStaticMarkup(<ChatModelControl {...props({ activeChat: chat, loadedModelRef: "org/model" })} />);
    expect(html).toContain("composer-model__dot--ready");
    expect(html).not.toContain("composer-model__load");
  });

  it("offers Load model beside the name when the thread's model is not the loaded one", () => {
    const html = renderToStaticMarkup(<ChatModelControl {...props({ activeChat: chat, loadedModelRef: "org/other" })} />);
    expect(html).not.toContain("composer-model__dot--ready");
    expect(html).toContain("composer-model__load");
  });

  it("names the model a one-turn swap sends the next message through", () => {
    const warm = { ref: "org/warm", name: "Warm 4B" } as ChatModelControlProps["warmModels"][number];
    const html = renderToStaticMarkup(
      <ChatModelControl {...props({ activeChat: chat, loadedModelRef: "org/model", warmModels: [warm], oneTurnOverride: warm })} />,
    );
    expect(html).toContain("next: Warm 4B");
  });
});

describe("threadRuntimeSummary", () => {
  it("reads the thread's launch values", () => {
    expect(threadRuntimeSummary(undefined)).toBeNull();
    expect(threadRuntimeSummary({ ...chat, cacheStrategy: "native", cacheBits: 0, contextTokens: 8192 } as ChatSession)).toBe("Native f16 · 8K context");
  });
});

describe("ChatHeader", () => {
  it("carries the thread name and no model controls", () => {
    const headerProps: ChatHeaderProps = {
      activeChat: chat,
      threadTitleDraft: "A thread",
      sidebarCollapsed: false,
      onToggleSidebar: noop,
      onThreadTitleDraftChange: noop,
      onRenameActiveThread: noop,
      onDeleteSessionDocument: async () => undefined,
      onRefreshWorkspace: async () => undefined,
      onSetError: noop,
    };
    const html = renderToStaticMarkup(<ChatHeader {...headerProps} />);
    expect(html).toContain("A thread");
    expect(html).not.toContain("badge success");
    expect(html).not.toContain("Unload");
  });
});
