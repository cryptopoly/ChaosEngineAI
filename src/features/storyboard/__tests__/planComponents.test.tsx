import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

// Counted, so a hook that runs only after an early return shows: every render must make the same calls.
const leadHoldCalls = vi.hoisted(() => ({ n: 0 }));
vi.mock("../lead/LeadHold", async (original) => {
  const real = await original<typeof import("../lead/LeadHold")>();
  return { ...real, useLeadHold: () => { leadHoldCalls.n += 1; return real.useLeadHold(); } };
});

import { StyleUseField } from "../StyleUseField";
import { PlanModelBar } from "../PlanModelBar";
import type { UseStoryboardResult } from "../useStoryboard";

const noop = () => undefined;

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 3, revision: 4, id: "0123456789abcdef", name: "Tea shop", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [], styles: [] }, shots: [], audio: [],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [], batches: [], undoStack: [], redoStack: [], ...extra,
  } as StoryboardProject;
}

function story(p: StoryboardProject): UseStoryboardResult {
  return {
    projectId: p.id, project: p, timeline: null, loading: false, error: null, notFound: false, notice: null,
    dismissNotice: noop, busy: false, batch: null, reload: async () => undefined, op: vi.fn(async () => true),
    opFrom: vi.fn(async () => true), undo: async () => undefined, redo: async () => undefined,
    startBatch: async () => true, cancelBatch: async () => undefined,
  } as unknown as UseStoryboardResult;
}

afterEach(() => vi.unstubAllGlobals());

describe("Plan tab parts (S8)", () => {
  it("offers to load a chat model when none is loaded", () => {
    const html = renderToStaticMarkup(
      <PlanModelBar chatModel={null} known choices={[{ key: "a", label: "Qwen3.8-27B", detail: "MLX 4-bit" }]} loading={false} onLoad={noop} />,
    );
    expect(html).toContain("No chat model is loaded.");
    expect(html).toContain("Qwen3.8-27B · MLX 4-bit");
    expect(html).toMatch(/class="primary-button">Load</);
    const none = renderToStaticMarkup(<PlanModelBar chatModel={null} known choices={[]} loading={false} onLoad={noop} />);
    expect(none).toContain("No chat model is installed yet.");
    const checking = renderToStaticMarkup(<PlanModelBar chatModel={null} known={false} choices={[]} loading={false} />);
    expect(checking).toContain("Checking the chat model");
  });

  it("calls the same hooks while the chat model is being checked as after (the Board and Shots open on that render)", () => {
    const calls = (known: boolean) => {
      leadHoldCalls.n = 0;
      renderToStaticMarkup(<PlanModelBar chatModel={null} known={known} choices={[]} loading={false} />);
      return leadHoldCalls.n;
    };
    expect(calls(false)).toBe(calls(true));
  });

  it("names the loaded model and whether it reads pictures", () => {
    const html = renderToStaticMarkup(
      <PlanModelBar chatModel={{ name: "Gemma 4", ref: "g", vision: true }} known choices={[]} loading={false} />,
    );
    expect(html).toContain("The writer: Gemma 4");
    expect(html).toContain("reads your pictures");
  });
});

describe("style and brand kit (S15)", () => {
  it("renders how shots use the style, and no logo or caption look", () => {
    const p = project({
      references: { characters: [], places: [], styles: [{ id: "r1", name: "Look", description: "", images: [], palette: ["#0a3d1a"] }] },
      brand: { logo: null, logoCorner: "bottom-right", captions: { font: "Avenir", colour: "#0a3d1a", position: "top" }, styleUse: "words" },
    });
    const html = renderToStaticMarkup(<StyleUseField story={story(p)} project={p} />);
    expect(html).toContain("How shots use the style");
    expect(html).toMatch(/checked=""[^>]*value="words"|value="words"[^>]*checked=""/);
    expect(html).not.toContain("logo");
    expect(html).not.toContain("Avenir");
  });
});
