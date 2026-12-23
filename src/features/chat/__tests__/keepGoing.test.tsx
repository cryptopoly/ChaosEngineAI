import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ChatSession } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { KeepGoingEyebrow } from "../ChatKeepGoing";
import { ChatThread, type ChatThreadProps } from "../ChatThread";
import { oldStudioThread } from "../studioChat";
import { clampHours, formatTimeLeft, nudgeBody } from "../keepGoing";

function threadProps(session: ChatSession): ChatThreadProps {
  const noop = () => undefined;
  return {
    activeChat: session, chatBusySessionId: null, chatScrollRef: { current: null }, serverLoading: null,
    engineLabel: "MLX", launchSettings: { contextTokens: 8192 }, busy: false, loadedModelRef: "q",
    onChatFileDrop: noop, onCopyMessage: noop, onRetryMessage: noop, onDeleteMessage: noop, onForkAtMessage: noop,
    warmModels: [], onAddVariant: noop, onDelveMessage: noop, onDetailsToggle: noop, onCancelGeneration: noop, onLoadModel: noop,
  } as unknown as ChatThreadProps;
}

describe("keep going helpers", () => {
  it("clamps the grant hours", () => {
    expect(clampHours(48)).toBe(12);
    expect(clampHours(0)).toBe(1);
    expect(clampHours(Number.NaN)).toBe(2);
  });

  it("formats the grant's time left", () => {
    expect(formatTimeLeft(5 * 3600 + 40 * 60 + 12)).toEqual({ hours: 5, minutes: 40 });
    expect(formatTimeLeft(null)).toBeNull();
  });

  it("strips the nudge's first line for the thread", () => {
    expect(nudgeBody("Keep going (automatic message 2 of 20 from the app, not from the user).\nNext step: X")).toBe("Next step: X");
    expect(nudgeBody("hello")).toBe("hello");
  });
});

describe("Keep going messages in the thread", () => {
  it("are labelled as the app's and look different from the user's", () => {
    const session = {
      id: "s1",
      title: "Ad",
      updatedAt: "now",
      model: "Qwen",
      messages: [
        { role: "user", text: "Make an ad" },
        { role: "user", text: "Keep going (automatic message 2 of 20 from the app, not from the user).\nNext step: render.", keepGoing: { nudge: 2, cap: 20 } },
      ],
    } as unknown as ChatSession;
    const html = renderToStaticMarkup(<ChatThread {...threadProps(session)} />);
    expect(html).toContain("message-bubble--keep-going");
    expect(html).toContain("Keep going: app message 2 of 20");
    expect(html).toContain("Next step: render.");
    expect(html).not.toContain("automatic message 2 of 20");
    expect(html.match(/message-bubble--keep-going/g)).toHaveLength(1);
    expect(renderToStaticMarkup(<KeepGoingEyebrow />)).toContain("Keep going: app message");
    // A plain chat has no banner about Studio.
    expect(html).not.toContain("chat-studio-banner");
  });

  it("an old Studio thread says the tools moved and links to its project", () => {
    const session = {
      id: "s2", title: "Ad", updatedAt: "now", model: "Qwen",
      messages: [
        { role: "user", text: "Make an ad" },
        { role: "assistant", text: "Done.", toolCalls: [{ id: "c1", name: "storyboard_generate", arguments: { project_id: "p9" }, result: "ok", elapsed: 1 }] },
      ],
    } as unknown as ChatSession;
    const html = renderToStaticMarkup(<ChatThread {...threadProps(session)} />);
    expect(html).toContain("chat-studio-banner");
    expect(html).toContain("This chat used the Studio tools");
    expect(html).toContain("Open its project");
    expect(oldStudioThread(session.messages)).toEqual({ projectId: "p9" });
    expect(oldStudioThread([{ studioPlans: [{ planId: "x" }] as never }])).toEqual({ projectId: null });
    expect(oldStudioThread([{ toolCalls: [{ id: "c", name: "calculator", arguments: {}, result: "4", elapsed: 0 }] }])).toBeNull();
  });
});
