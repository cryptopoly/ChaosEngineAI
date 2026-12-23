import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot, StoryboardSong } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { SongPanel } from "../song/SongPanel";
import { songLength, songLonger } from "../song/songLogic";
import type { UseStoryboardResult } from "../useStoryboard";

const noop = () => undefined;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function song(seconds: number): StoryboardSong {
  return {
    path: "song.wav", hash: null, title: "Harbour", seconds, bpm: 120, beats: [],
    sections: [{ start: 0, end: seconds, label: "A", energy: 0.5 }] as StoryboardSong["sections"],
    lyrics: ["first line"], clipId: "a1", libraryId: null, rough: false, note: "", analysedAt: 0,
  };
}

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
    startBatch: async () => true, cancelBatch: async () => undefined, call: vi.fn(async () => true),
  } as unknown as UseStoryboardResult;
}

describe("A song longer than the film (S-O item 3)", () => {
  it("says so beside Time the lyrics", () => {
    const p = project({ shots: [shot("s1"), shot("s2")], song: song(64) });
    const html = renderToStaticMarkup(<SongPanel story={story(p)} project={p} />);
    expect(html).toContain("The song runs 1:04; the shots add up to 0:08. Lines after 0:08 do not show until the film is that long.");
    expect((html.match(/>Cut the song (?:into shots|again)</g) ?? []).length).toBe(1); // the question's own (ST-22)
  });

  it("says nothing when the shots cover the song", () => {
    const p = project({ shots: Array.from({ length: 16 }, (_, i) => shot(`s${i}`)), song: song(64) });
    expect(renderToStaticMarkup(<SongPanel story={story(p)} project={p} />)).not.toContain("song-lyrics__longer");
    expect(songLonger(64, 64.5)).toBe(false);
    expect(songLonger(64, undefined)).toBe(false);
    expect(songLonger(66, 64)).toBe(true);
  });
});

describe("Length and an attached song (S-O item 4)", () => {
  it("a song's length is offered only within the film's limits", () => {
    expect(songLength(900)).toBe(600);
    expect(songLength(3)).toBeNull();
  });
});
