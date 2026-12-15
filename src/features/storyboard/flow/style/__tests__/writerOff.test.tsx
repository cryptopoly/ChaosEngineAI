/**
 * Journey review m2: with no chat model the Style and Cast steps' writer buttons are off and say why, as on Shots.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const planStatus = vi.hoisted(() => ({ current: null as unknown }));
vi.mock("../../../usePlan", async (importOriginal) => {
  const real = await importOriginal<typeof import("../../../usePlan")>();
  return { ...real, usePlanStatus: () => ({ status: planStatus.current, error: null, reload: async () => undefined }) };
});

import type { UseStoryboardResult } from "../../../useStoryboard";
import { CastStep } from "../../CastStep";
import type { FlowStepProps } from "../../stepProps";
import { StyleStep } from "../../StyleStep";

const noop = () => undefined;

const project = {
  schemaVersion: 4, revision: 4, id: "0123456789abcdef", name: "Elara", createdAt: 0,
  defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
  references: { characters: [{ id: "r_a", kind: "character", name: "Mia", description: "", images: [], candidates: [] }], places: [], styles: [] },
  shots: [], audio: [], plan: { brief: "A fantasy trailer", filmSeconds: 60 },
  export: { aiLabel: { embedTag: true } }, captions: [], batches: [], undoStack: [], redoStack: [],
} as unknown as StoryboardProject;

function render(Step: typeof StyleStep, chatModels: { key: string; label: string }[]) {
  const props = {
    story: { project, busy: false, batch: null, op: vi.fn(async () => true) } as unknown as UseStoryboardResult,
    project, timeline: {} as FlowStepProps["timeline"], guide: null,
    deps: { imageGallery: [], videoGallery: [], imageModels: [], videoModels: [], chat: { chatModels } },
    render: {} as FlowStepProps["render"], onTab: noop, onOpenShot: noop,
    focus: { shotId: null, onFocused: noop, editRequest: null, onEditRequestHandled: noop },
    leadCard: null, overview: {} as FlowStepProps["overview"],
  } as unknown as FlowStepProps;
  return renderToStaticMarkup(<Step {...props} />);
}

const writerButtons = (html: string) => [...html.matchAll(/<button[^>]*class="flow-writer-button[^"]*"[^>]*>/g)].map((m) => m[0]);

describe("Style and Cast without a chat model (m2)", () => {
  it("turn the writer's buttons off and say why, once the status says none is loaded", () => {
    planStatus.current = { chatModel: null };
    for (const Step of [StyleStep, CastStep]) {
      const html = render(Step, []);
      expect(html).toContain("No chat model is installed. Get one under Chat &gt; Models and the writer can write.");
      const buttons = writerButtons(html);
      expect(buttons.length).toBeGreaterThan(0);
      for (const button of buttons) expect(button).toContain("disabled");
    }
    expect(render(StyleStep, [{ key: "q", label: "Qwen" }])).toContain("No chat model is loaded. Load one under Writer on Overview, or in Chat, and the writer can write.");
  });

  it("leave them on while a chat model is loaded, or while the status is not known yet", () => {
    for (const status of [{ chatModel: "Qwen" }, null]) {
      planStatus.current = status;
      for (const button of writerButtons(render(CastStep, []))) expect(button).not.toContain("disabled");
    }
  });
});
