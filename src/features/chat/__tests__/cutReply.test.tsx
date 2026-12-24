import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ChatMessage, ChatSession, GenerationMetrics } from "../../../types";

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

describe("a reply says what the limits did to it (CHAT-06, CHAT-07, CHAT-08)", () => {
  const notes = (metrics: Partial<GenerationMetrics>, more: Partial<ChatMessage> = {}) => {
    const html = thread([asked, {
      ...answered(),
      metrics: { finishReason: "stop", promptTokens: 700, completionTokens: 60, totalTokens: 760, tokS: 9, contextTokens: 8192, ...metrics } as GenerationMetrics,
      ...more,
    }]);
    return [...html.matchAll(/reply-note">([^<]*)</g)].map((found) => found[1]);
  };

  it.each([
    ["ended at Max tokens", { finishReason: "length" }, {}, /^Cut off at the limit of 60 tokens\. Raise Max tokens/],
    ["ended with the context", { finishReason: "length", completionTokens: 7485 }, {}, /^Cut off: the context of .* tokens is full/],
    ["thought until the limit", { finishReason: "length" }, { text: "", reasoning: "Hm." }, /^No answer: the thinking used up the limit of 60 tokens/],
    ["was longer than the context", { promptTokens: 9000 }, {}, /^This was longer than the loaded context/],
    ["did not get one message", { leftOutMessages: 1 }, {}, /did not get 1 earlier message\./],
    ["did not get some messages", { leftOutMessages: 4 }, {}, /did not get 4 earlier messages\./],
    ["did not get one picture", { leftOutPictures: 1 }, {}, /did not get 1 earlier picture: it does not fit/],
    ["did not get some pictures", { leftOutPictures: 8 }, {}, /did not get 8 earlier pictures: they do not fit/],
    ["got a part of the documents", { documentsCut: true }, {}, /^The documents do not fit the context whole/],
    ["got only the names of the documents", { documentsCut: "all" }, {}, /^There was no room for the text of the documents/],
  ] as const)("%s", (_name, metrics, more, text) => {
    expect(notes(metrics, more)).toEqual([expect.stringMatching(text)]);
  });

  it("a whole reply, and one with a mark of its own, has none", () => {
    expect(notes({})).toEqual([]);
    expect(notes({ finishReason: "length" }, { cut: { reason: "stopped" } })).toEqual([]);
    expect(notes({ contextTokens: null, promptTokens: 9000 })).toEqual([]);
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
  expect(button([{ ...asked, id: "q2" }, reply])).toContain('aria-disabled="false"');
  for (const before of [[], [{ ...asked, id: "q1" }]]) {
    // aria-disabled, not disabled: with the keyboard one can still reach the reason.
    expect(button([...before, reply])).toMatch(/ aria-disabled="true" title="The question for this reply was deleted/);
    expect(button([...before, reply])).not.toContain('disabled=""');
  }
});

describe("the technical chips of a reply (SC-20)", () => {
  const note = "GGUF generation is running through the local llama.cpp server, which fell back to native f16 cache.";
  const reply = (promptTokens: number): ChatMessage => ({
    ...answered(),
    metrics: {
      finishReason: "stop", promptTokens, completionTokens: 192, totalTokens: promptTokens + 192, tokS: 40, contextTokens: 8192,
      engineLabel: "llama.cpp", cacheLabel: "Native f16", runtimeNote: note, perfTelemetry: { cpuPercent: 31 },
    } as unknown as ChatMessage["metrics"],
  });

  it("are inside Model details, and the note is there in full", () => {
    const [outside, details] = thread([asked, reply(1000)]).split('<details class="message-details">');
    expect(outside).not.toMatch(/substrate-chip|perf-chip/);
    expect(details.split("</summary>")[0]).not.toContain("perf-chip");
    expect(details).toContain("CPU 31%");
    expect(details).toContain(`<p>${note}</p>`);
    expect(details).not.toContain("…");
  });

  it("only a context that is nearly full shows without opening them", () => {
    const summary = thread([asked, reply(7000)]).split('<details class="message-details">')[1].split("</summary>")[0];
    expect(summary).toMatch(/perf-chip--warn"[^>]*>Context 88%/);
  });
});

it("the notice of a stopped model is one sentence with Load again", () => {
  const html = renderToStaticMarkup(<EngineStoppedBanner modelName="Tide 8B" busy={false} onLoadAgain={noop} onDismiss={noop} />);
  expect(html).toContain("Tide 8B stopped working and is no longer loaded.");
  expect(html).toContain(">Load again</button>");
});
