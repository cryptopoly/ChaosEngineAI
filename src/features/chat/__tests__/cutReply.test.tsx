import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ChatMessage, ChatSession } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ChatThread, type ChatThreadProps } from "../ChatThread";
import { EngineStoppedBanner } from "../EngineStoppedBanner";

const noop = () => undefined;
const RETRY = 'aria-label="Retry response"';

function thread(messages: ChatMessage[], busy = false): string {
  const props: ChatThreadProps = {
    activeChat: { id: "s1", title: "Tides", updatedAt: "now", model: "Tide 8B", messages } as unknown as ChatSession,
    chatBusySessionId: busy ? "s1" : null,
    chatScrollRef: { current: null },
    serverLoading: null,
    engineLabel: "llama.cpp",
    launchSettings: { contextTokens: 8192 } as ChatThreadProps["launchSettings"],
    busy: false,
    loadedModelRef: "tide",
    onChatFileDrop: noop, onCopyMessage: noop, onRetryMessage: noop, onDeleteMessage: noop, onForkAtMessage: noop,
    warmModels: [], onAddVariant: noop, onDelveMessage: noop, onDetailsToggle: noop, onCancelGeneration: noop, onLoadModel: noop,
  };
  return renderToStaticMarkup(<ChatThread {...props} />);
}

const asked: ChatMessage = { role: "user", text: "What is a tide?" };
const answered = (cut?: ChatMessage["cut"]): ChatMessage => ({ role: "assistant", text: "Tides are", cut });

describe("a reply that is not whole says so (BC-01, BC-02)", () => {
  it.each([
    ["stopped", "Stopped"],
    ["failed", "Cut off: the model stopped responding"],
    ["runaway", "Cut off: the reply did not come to an end"],
  ] as const)("%s", (reason, label) => {
    expect(thread([asked, answered({ reason })])).toContain(`>${label}</small>`);
  });

  it("a finished reply, and one saved before this was kept, shows nothing", () => {
    for (const message of [answered(), answered(null)]) {
      expect(thread([asked, message])).not.toMatch(/Stopped|Cut off/);
    }
  });
});

describe("Retry on a message that got no reply", () => {
  const count = (html: string) => html.split(RETRY).length - 1;

  it("is on the last message only, and not while its reply is being made", () => {
    expect(count(thread([asked]))).toBe(1);
    expect(count(thread([asked, answered()]))).toBe(1); // the reply's own
    expect(count(thread([asked], true))).toBe(0);
  });
});

it("a reply whose question was deleted has no Retry, and says why", () => {
  const button = (messages: ChatMessage[]) => {
    const html = thread(messages);
    return html.slice(0, html.lastIndexOf(RETRY)).split("<button").pop() ?? "";
  };
  const reply = { ...answered(), id: "q2-reply" };
  expect(button([{ ...asked, id: "q2" }, reply])).not.toContain("disabled");
  for (const before of [[], [{ ...asked, id: "q1" }]]) {
    expect(button([...before, reply])).toMatch(/disabled="" title="The question for this reply was deleted/);
  }
});

it("the notice of a stopped model is one sentence with Load again", () => {
  const html = renderToStaticMarkup(<EngineStoppedBanner modelName="Tide 8B" busy={false} onLoadAgain={noop} onDismiss={noop} />);
  expect(html).toContain("Tide 8B stopped working and is no longer loaded.");
  expect(html).toContain(">Load again</button>");
});
