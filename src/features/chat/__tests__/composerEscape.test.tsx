import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("../../voice/ComposerMicButton", () => ({ ComposerMicButton: () => null }));

import { ChatComposer, escapeStopsReply, type ChatComposerProps } from "../ChatComposer";

// D0276: Esc stops the streaming reply, only while it streams and the composer is empty.
const esc = { key: "Escape", defaultPrevented: false, isComposing: false, inOtherField: false };

describe("escapeStopsReply", () => {
  it("stops a streaming reply when the composer is empty", () => {
    expect(escapeStopsReply(esc, true, "", 0, false)).toBe(true);
    expect(escapeStopsReply(esc, true, "   \n", 0, false)).toBe(true);
  });

  it("does nothing when no reply is streaming", () => {
    expect(escapeStopsReply(esc, false, "", 0, false)).toBe(false);
  });

  it("leaves a typed draft or an attached image alone", () => {
    expect(escapeStopsReply(esc, true, "next question", 0, false)).toBe(false);
    expect(escapeStopsReply(esc, true, "", 1, false)).toBe(false);
  });

  it("gives way to a dialog or menu that took Esc, an open IME composition or another text field", () => {
    expect(escapeStopsReply({ ...esc, defaultPrevented: true }, true, "", 0, false)).toBe(false);
    expect(escapeStopsReply(esc, true, "", 0, true)).toBe(false);
    expect(escapeStopsReply({ ...esc, isComposing: true }, true, "", 0, false)).toBe(false);
    expect(escapeStopsReply({ ...esc, inOtherField: true }, true, "", 0, false)).toBe(false);
  });

  it("ignores other keys", () => {
    expect(escapeStopsReply({ ...esc, key: "Enter" }, true, "", 0, false)).toBe(false);
  });
});

function composer(over: Partial<ChatComposerProps> = {}) {
  const noop = () => undefined;
  const props = {
    draftMessage: "", pendingImages: [], loadedModelRef: "m", loadedModelCapabilities: null, thinkingMode: "off",
    reasoningEffort: "medium", enableTools: false, chatBusySessionId: null, activeChat: undefined,
    launchSettings: { temperature: 0.7, cacheStrategy: "native", cacheBits: 0 },
    temperatureOverride: null, samplerOverrides: {}, kvStrategyOverride: null, onKvStrategyOverrideChange: noop,
    availableCacheStrategies: [], showSlashMenu: false, slashMatches: [], slashIndex: 0, setSlashIndex: noop,
    onDraftMessageChange: noop, onPendingImagesChange: noop, onSendMessage: noop, onCancelGeneration: noop, onClearDraft: noop,
    onChatFileDrop: noop, onToggleTools: noop, onSetError: noop, onTemperatureOverrideChange: noop, onSamplerOverridesChange: noop,
    runSlashCommand: noop, handleEffortOff: noop, handleEffortChange: noop,
    ...over,
  } as unknown as ChatComposerProps;
  return renderToStaticMarkup(<ChatComposer {...props} />);
}

const chat = { id: "s1", title: "Tides", messages: [] } as unknown as ChatComposerProps["activeChat"];

describe("the Stop button", () => {
  it("names the Esc key while a reply streams", () => {
    expect(composer({ chatBusySessionId: "s1", activeChat: chat })).toContain('title="Stop the reply (Esc)"');
    expect(composer()).not.toContain("Stop the reply (Esc)");
  });

  it("is not offered for another chat's reply: one line says who is writing and leads there", () => {
    const html = composer({ chatBusySessionId: "s2", activeChat: chat, otherChatTitle: "Boat hire", onOpenOtherChat: () => undefined });
    expect(html).not.toContain(">Stop</button>");
    expect(html).toContain("&quot;Boat hire&quot; is writing a reply. You can send here when it is done.</span>");
    expect(html).toContain(">Go to that chat</button>");
    expect(html).toMatch(/disabled="" title="&quot;Boat hire&quot; is writing a reply[^"]*">Send</);
    expect(composer({ activeChat: chat })).not.toContain("is writing a reply");
  });
});
