/**
 * Journey review M2: with no chat model loaded the Shots step's writer buttons (Suggest shots, Redo all shots and each
 * row's Rewrite) are off and say why, like the other steps, instead of doing nothing when clicked.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const planStatus = vi.hoisted(() => ({ current: null as unknown }));
vi.mock("../../../usePlan", async (importOriginal) => {
  const real = await importOriginal<typeof import("../../../usePlan")>();
  return { ...real, usePlanStatus: () => ({ status: planStatus.current, error: null, reload: async () => undefined }) };
});

import type { UseStoryboardResult } from "../../../useStoryboard";
import { ShotsStep, writerMissing } from "../../ShotsStep";
import type { FlowStepProps } from "../../stepProps";

const noop = () => undefined;
const t = (_key: string, options: { defaultValue: string }) => options.defaultValue;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "x", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function project(shots: StoryboardShot[]): StoryboardProject {
  return {
    schemaVersion: 4, revision: 4, id: "0123456789abcdef", name: "Elara", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [], styles: [] }, shots, audio: [],
    plan: { brief: "A one-minute fantasy trailer", filmSeconds: 60 },
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [], batches: [], undoStack: [], redoStack: [],
  } as unknown as StoryboardProject;
}

function render(p: StoryboardProject, chatModels: { key: string; label: string }[]) {
  const props = {
    story: { project: p, busy: false, batch: null, op: vi.fn(async () => true), undo: async () => undefined } as unknown as UseStoryboardResult,
    project: p, timeline: {} as FlowStepProps["timeline"], guide: null,
    deps: { imageGallery: [], videoGallery: [], imageModels: [], videoModels: [], chat: { chatModels }, onOpenAppTab: noop },
    render: {} as FlowStepProps["render"], onTab: noop, onOpenShot: noop,
    focus: { shotId: null, onFocused: noop, editRequest: null, onEditRequestHandled: noop },
    leadCard: null, overview: {} as FlowStepProps["overview"],
  } as unknown as FlowStepProps;
  return renderToStaticMarkup(<ShotsStep {...props} />);
}

describe("Shots step without a chat model (M2)", () => {
  it("writerMissing says why only once the status is known and nothing is loaded", () => {
    expect(writerMissing(false, false, true, t)).toBeNull();
    expect(writerMissing(true, true, true, t)).toBeNull();
    expect(writerMissing(true, false, true, t)).toContain("No chat model is loaded.");
    expect(writerMissing(true, false, false, t)).toContain("No chat model is installed.");
  });

  it("Suggest shots is off with the reason when no chat model is loaded", () => {
    planStatus.current = { chatModel: null, style: { mode: "words", stillModel: null, pictureSlots: 0, words: "", problem: null } };
    const html = render(project([]), [{ key: "m", label: "Model" }]);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="No chat model is loaded\.[^"]*"[^>]*>.*?Suggest shots/);
    expect(html).toContain("No chat model is loaded.");
    expect(html).not.toContain("Planning");
  });

  it("Redo all shots and Rewrite are off too, and with none installed the bar opens Chat Models", () => {
    planStatus.current = { chatModel: null, style: { mode: "words", stillModel: null, pictureSlots: 0, words: "", problem: null } };
    const html = render(project([shot("a")]), []);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="No chat model is installed\.[^"]*"[^>]*>.*?Redo all shots/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="No chat model is installed\.[^"]*"[^>]*>.*?Rewrite/);
    expect(html).toContain("Open Chat Models");
  });

  it("with a chat model loaded the writer's buttons are on", () => {
    planStatus.current = { chatModel: { name: "Qwen", ref: "q", vision: false }, style: { mode: "words", stillModel: null, pictureSlots: 0, words: "", problem: null } };
    const html = render(project([]), [{ key: "m", label: "Model" }]);
    expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*>[^<]*<svg[^>]*>.*?Suggest shots/);
    expect(html).toContain("The writer: Qwen");
  });
});
