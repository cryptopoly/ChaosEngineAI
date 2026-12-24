import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import "../../i18n";
import { ChatThread, type ChatThreadProps } from "../../features/chat/ChatThread";
import { stopReason } from "../../features/storyboard/exportReadiness";
import { CutPlanReview } from "../../features/storyboard/song/CutPlanReview";
import type {
  BusyAdvice, ChatMessage, ChatSession, GenerationProgressSnapshot, StoryboardCutPlan, StoryboardProject, StoryboardReadiness,
} from "../../types";
import { LiveProgress } from "../LiveProgress";
import { RunEstimateStrip } from "../RunEstimateStrip";

/** What the backend wrote. The page has words of its own for the key beside it, so this must never show. */
const RAW = "Written by the backend";
const noop = () => undefined;

describe("the places that show a sentence of the backend take the page's own words for it", () => {
  it("the line of a running job", () => {
    const realProgress = {
      kind: "image", active: true, phase: "loading", message: RAW, say: { key: "loading", name: "FLUX.1-dev" }, step: 0, totalSteps: 0,
      startedAt: 1, updatedAt: 1, elapsedSeconds: 1, runLabel: null,
    } as GenerationProgressSnapshot;
    const html = renderToStaticMarkup(
      <LiveProgress title="Picture" startedAt={1} phases={[{ id: "loading", label: "Load", estimatedSeconds: 9 }]} realProgress={realProgress} />,
    );
    expect(html).toContain("Loading FLUX.1-dev");
    expect(html).not.toContain(RAW);
  });

  it("the busy line over a Studio's button", () => {
    const job = { key: "jobFrom", source: { key: "storyboard" }, job: { key: "jobNamed", label: "Harbour", job: { key: "video" } } };
    const busy = { level: "slower", message: RAW, say: { key: "slower", job, used: 34.5, total: 64 }, jobs: [] } as unknown as BusyAdvice;
    const html = renderToStaticMarkup(
      <RunEstimateStrip seconds={40} peakGb={9} totalGb={64} diskMb={12} basis="estimated" risk="safe" busy={busy} action={null} />,
    );
    expect(html).toContain("Harbour");
    expect(html).not.toContain(RAW);
  });

  it("the note of a cut plan", () => {
    const plan = {
      shots: [], sections: [], mode: "replace", totalSeconds: 8, clipSeconds: 5, clipSecondsSource: "default", videoModel: null, rough: false,
      note: RAW, noteSay: [{ key: "noBeats", cap: 5 }],
    } as StoryboardCutPlan;
    const html = renderToStaticMarkup(
      <CutPlanReview plan={plan} project={{ shots: [] } as unknown as StoryboardProject} busy={false} onUse={noop} onDiscard={noop} />,
    );
    expect(html).toContain("No beats were found");
    expect(html).not.toContain(RAW);
  });

  it("what stops the export", () => {
    const stop = { code: "missing-clips", message: RAW, shotIds: ["s1"], action: null, data: { total: 4 } };
    const reason = stopReason({ ready: false, stops: [stop], worthFixing: [], info: [] } as unknown as StoryboardReadiness);
    expect(reason).toMatch(/4/);
    expect(reason).not.toBe(RAW);
  });

  it("the heat warning of a reply", () => {
    const messages: ChatMessage[] = [{ role: "user", text: "Hi" }, { role: "assistant", text: "Hello", thermalWarning: { state: "critical", message: RAW } }];
    const props = {
      activeChat: { id: "s1", title: "Tides", updatedAt: "now", model: "Tide 8B", messages } as unknown as ChatSession,
      chatBusySessionId: null, chatScrollRef: { current: null }, serverLoading: null, engineLabel: "llama.cpp",
      launchSettings: { contextTokens: 8192 }, busy: false, loadedModelRef: "tide", warmModels: [],
      onChatFileDrop: noop, onCopyMessage: noop, onRetryMessage: noop, onDeleteMessage: noop, onForkAtMessage: noop, onAddVariant: noop,
      onDelveMessage: noop, onDetailsToggle: noop, onCancelGeneration: noop, onLoadModel: noop,
    } as unknown as ChatThreadProps;
    const html = renderToStaticMarkup(<ChatThread {...props} />);
    expect(html).toContain("thermally throttling");
    expect(html).not.toContain(RAW);
  });
});
