import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ChatSession, KeepGoingRun } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { initI18n } from "../../../i18n";
import { KeepGoingEyebrow, stopReason } from "../ChatKeepGoing";
import { ChatThread, type ChatThreadProps } from "../ChatThread";
import { oldStudioThread } from "../studioChat";
import { KEEP_GOING_STOP_CODES, clampHours, formatTimeLeft, nudgeBody } from "../keepGoing";

function run(over: Partial<KeepGoingRun> = {}): KeepGoingRun {
  return {
    runId: "kg-1",
    sessionId: "s1",
    state: "running",
    phase: "turn",
    nudges: 3,
    cap: 20,
    goal: "Make a 2 minute ad",
    projectId: "p1",
    startedAt: 1,
    updatedAt: 2,
    noProgress: 0,
    stopCode: null,
    stopReason: null,
    stopDetail: null,
    stoppedAt: null,
    resumable: false,
    grant: { mode: "auto", until: 100, secondsLeft: 5 * 3600 + 40 * 60 },
    gpuMode: "auto",
    turnRunning: true,
    pendingPlans: 0,
    messageCount: 6,
    ...over,
  };
}

const t = ((key: string, opts: Record<string, unknown> = {}) => {
  let text = String(opts.defaultValue ?? key);
  for (const [name, value] of Object.entries(opts)) text = text.replace(`{${name}}`, String(value));
  return text;
}) as unknown as Parameters<typeof stopReason>[0];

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
    expect(clampHours(Number.NaN)).toBe(6);
  });

  it("formats the grant's time left", () => {
    expect(formatTimeLeft(5 * 3600 + 40 * 60 + 12)).toEqual({ hours: 5, minutes: 40 });
    expect(formatTimeLeft(null)).toBeNull();
  });

  it("strips the nudge's first line for the thread", () => {
    expect(nudgeBody("Keep going (automatic message 2 of 20 from the app, not from the user).\nNext step: X")).toBe("Next step: X");
    expect(nudgeBody("hello")).toBe("hello");
  });

  it("shows the app's words for a stop code, with details", async () => {
    const i18n = await initI18n({ forceLocale: "en" });
    const tr = i18n.getFixedT("en", "chat") as unknown as typeof t;
    expect(stopReason(tr, run({ state: "stopped", stopCode: "cap_reached", cap: 20 }))).toBe("reached the limit of 20 nudges.");
    expect(stopReason(t, run({ state: "stopped", stopCode: "cap_reached", stopReason: "Reached the limit of 20 nudges." }))).toContain("20 nudges");
    expect(stopReason(tr, run({ state: "stopped", stopCode: "repeated_error", stopDetail: "no video model" }))).toContain("no video model");
    expect(stopReason(t, run({ state: "stopped", stopCode: "new_code", stopReason: "English reason" }))).toBe("English reason");
    // FU-198: a stall says why nothing changed.
    expect(stopReason(tr, run({ state: "stopped", stopCode: "calls_unreadable", stopDetail: "storyboard_audio: x" }))).toBe(
      "the model's tool calls could not be read 3 turns in a row, so they never ran: storyboard_audio: x",
    );
    expect(stopReason(tr, run({ state: "stopped", stopCode: "call_refused", stopDetail: "storyboard_audio: y" }))).toContain(
      "the same call was refused",
    );
    // FU-207: a stalled job.
    expect(stopReason(tr, run({ state: "stopped", stopCode: "job_stalled", stallMinutes: 20, stopDetail: "captions 7271" }))).toBe(
      "a job has made no progress for 20 minutes: captions 7271",
    );
  });

  it("D0230: every stop code has English words, the lead's two included, and Studio off is gone", async () => {
    const i18n = await initI18n({ forceLocale: "en" });
    for (const code of KEEP_GOING_STOP_CODES) {
      expect(i18n.exists(`keepGoing.stop.${code}`, { ns: "chat" }), code).toBe(true);
    }
    expect(KEEP_GOING_STOP_CODES).toContain("asked_owner");
    expect(KEEP_GOING_STOP_CODES).toContain("needs_owner");
    expect(KEEP_GOING_STOP_CODES).not.toContain("studio_off");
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
