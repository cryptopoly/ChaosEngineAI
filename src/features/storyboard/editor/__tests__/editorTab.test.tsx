import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot, StoryboardTimeline } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const film = vi.hoisted(() => ({ failed: [] as string[] }));
vi.mock("../../preview/useRoughCut", async (original) => {
  const real = await original<typeof import("../../preview/useRoughCut")>();
  const useRoughCut: typeof real.useRoughCut = (...args) => {
    const player = real.useRoughCut(...args);
    return { ...player, load: { ...player.load, failed: film.failed } };
  };
  return { ...real, useRoughCut };
});

import { EditorTab } from "../EditorTab";
import { ClipPanel } from "../ClipPanel";
import { MusicPanel } from "../MusicPanel";
import type { UseStoryboardResult } from "../../useStoryboard";
import type { UseStoryboardRenderResult } from "../../useStoryboardRender";

const noop = () => undefined;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: id, status: "done", stillPrompt: "", motionPrompt: "", referenceImages: [],
    startFrom: "upload", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [{ id: "t1", still: null, clip: `media/${id}/t1/clip.mp4`, hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "upload" }],
    activeTake: "t1", transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false, ...extra,
  } as StoryboardShot;
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 3, revision: 4, id: "0123456789abcdef", name: "Holiday", createdAt: 0, editor: true,
    defaults: { width: 1920, height: 1080, fps: 30, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "1080p" },
    references: { characters: [], places: [], styles: [] }, shots: [], audio: [],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [], batches: [], undoStack: [], redoStack: [], ...extra,
  } as StoryboardProject;
}

function timeline(p: StoryboardProject): StoryboardTimeline {
  let at = 0;
  const shots = p.shots.map((s) => {
    const span = { id: s.id, start: at, end: at + 4, duration: 4, source_in: 0, source_out: 4, transition_type: "cut", transition_seconds: 0, measured: true, ready: true };
    at += 4;
    return span;
  });
  return { total: at, shots, audio: [], problems: [] } as StoryboardTimeline;
}

const story = (p: StoryboardProject) =>
  ({ projectId: p.id, project: p, busy: false, op: vi.fn(async () => true), reload: async () => undefined }) as unknown as UseStoryboardResult;
const render = { job: null, starting: false, error: null, needsVideoTools: false, preview: null, exported: null, previewVersion: 0, startedAt: 0, start: vi.fn(), cancel: vi.fn(), clearError: noop } as unknown as UseStoryboardRenderResult;

describe("the Editor tab (D0224)", () => {
  it("starts as one big Add files area", () => {
    const p = project();
    const html = renderToStaticMarkup(<EditorTab story={story(p)} project={p} timeline={timeline(p)} render={render} onTab={noop} />);
    expect(html).toContain("Make a film from your own files");
    expect(html).toContain("Add videos, pictures and music");
    expect(html).toContain('type="file"');
    expect(html).toContain("multiple");
  });

  it("shows the player, the clips in order, music and Export once files are in", () => {
    const p = project({ shots: [shot("beach"), shot("sunset", { holdStill: true })] });
    const html = renderToStaticMarkup(<EditorTab story={story(p)} project={p} timeline={timeline(p)} render={render} onTab={noop} />);
    expect(html.indexOf("Select beach")).toBeLessThan(html.indexOf("Select sunset"));
    expect(html).toContain("Export MP4");
    expect(html).toContain("Save as variant");
    expect(html).toContain("No music yet");
  });

  it("names the clips that could not be read", () => {
    const p = project({ shots: [shot("beach")] });
    const html = () => renderToStaticMarkup(<EditorTab story={story(p)} project={p} timeline={timeline(p)} render={render} onTab={noop} />);
    expect(html()).not.toContain("could not be read");
    film.failed = ["media/beach/t1/clip.mp4"];
    expect(html()).toContain("1 file could not be read");
    film.failed = [];
  });

  it("names the shot that stopped the export, with the technical text folded away (VID-04)", () => {
    const p = project({ shots: [shot("beach"), shot("sunset")] });
    const job = {
      renderId: "r", projectId: p.id, preview: false, state: "failed", progress: 0, message: "", error: "ShotRenderError: moov atom not found",
      failedShot: { id: "sunset", number: 2, title: "sunset", unreadable: true },
    };
    const html = renderToStaticMarkup(<EditorTab story={story(p)} project={p} timeline={timeline(p)} render={{ ...render, job } as never} onTab={noop} />);
    expect(html).toContain("The export stopped at &quot;Shot 2: sunset&quot;: its file cannot be read.");
    expect(html).toMatch(/<details class="debug-details">.*moov atom not found<\/pre>/);
  });

  it("offers trim fields for a clip and a length for a picture, and splits only inside", () => {
    const p = project({ shots: [shot("beach"), shot("sunset", { holdStill: true, seconds: 3 })] });
    const t = timeline(p);
    const clip = renderToStaticMarkup(<ClipPanel shot={p.shots[0]} index={0} span={t.shots[0]} sourceSeconds={4} playheadS={9} disabled={false} op={vi.fn()} onRemoved={noop} />);
    expect(clip).toContain("Starts at (s)");
    expect(clip).not.toContain("Comes in with"); // the first clip has nothing to come in from
    expect(clip).toMatch(/<button[^>]*disabled=""[^>]*title="Move the playhead/);
    const cut = { ...p.shots[0], trimIn: 1, trimOut: 3 };
    const fields = renderToStaticMarkup(<ClipPanel shot={cut} index={0} span={t.shots[0]} sourceSeconds={4.0417} playheadS={9} disabled={false} op={vi.fn()} onRemoved={noop} />);
    expect(fields).toMatch(/min="0" max="2\.9"[^>]*value="1"/); // the two cannot cross (VID-14)
    expect(fields).toMatch(/min="1\.1" max="4\.04"[^>]*value="3"/);
    const picture = renderToStaticMarkup(<ClipPanel shot={p.shots[1]} index={1} span={t.shots[1]} sourceSeconds={null} playheadS={5} disabled={false} op={vi.fn()} onRemoved={noop} />);
    expect(picture).toContain("Seconds on screen");
    expect(picture).toContain("Comes in with");
    expect(picture).not.toContain("own sound");
  });

  it("lists music with volume, fades and repeat", () => {
    const p = project({
      audio: [{ id: "a1", kind: "music", source: { path: "media/audio/a1.mp3", hash: null, measuredSeconds: 95, clonedVoice: false, label: "Summer song" }, anchor: null, start: 0, trimIn: 0, trimOut: null, gainDb: -6, fadeIn: 0, fadeOut: 2, duck: true, loop: false, status: "ok" }],
    } as Partial<StoryboardProject>);
    const html = renderToStaticMarkup(<MusicPanel project={p} disabled={false} op={vi.fn()} />);
    expect(html).toContain("Summer song");
    expect(html).toContain("Volume: 50%");
    expect(html).toContain("Repeat to fill the film");
  });
});
