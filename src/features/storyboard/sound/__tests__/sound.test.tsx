/**
 * Film sound layers (B1491), without a DOM: the settings' defaults, which shots have music muted in their own sound,
 * the gain the film gives a shot's sound and a lane clip, the rest dialog's ambience row, and the sound card and the
 * clip note rendered once. Translations and the API are stand-ins.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { RestPlan } from "../../../../api/storyboardLead";
import type { StoryboardAudioClip, StoryboardProject, StoryboardShot } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
vi.mock("../soundApi", () => ({
  getAmbience: vi.fn(async () => null),
  makeAmbience: vi.fn(),
  getAmbienceJob: vi.fn(),
  cancelAmbienceJob: vi.fn(),
}));

import type { UseStoryboardResult } from "../../useStoryboard";
import { restNeeds, restRows } from "../../flow/rest/restLogic";
import { ClipMusicNote } from "../ClipMusicNote";
import { SoundLayersCard } from "../SoundLayersCard";
import { bedCount, clampLayer, clipMusic, dbText, layerGainDb, levelGainDb, nativeDbFor, soundSettings } from "../soundLogic";

function shot(id: string, sound: { rmsDb: number | null; peakDb: number | null; music: boolean } | null, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: id, status: "done", stillPrompt: "", motionPrompt: "", referenceImages: [], startFrom: "generate",
    endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1,
    takes: [{ id: `t${id}`, still: null, clip: "c.mp4", hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "generate", basis: null,
      sound: sound ? { ...sound, heldNotes: sound.music ? 14 : 0 } : null }],
    activeTake: `t${id}`, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false, ...extra,
  } as StoryboardShot;
}

function clip(id: string, kind: StoryboardAudioClip["kind"], role: "ambience" | null = null): StoryboardAudioClip {
  return { id, kind, role, source: { path: `${id}.wav`, hash: null, measuredSeconds: 4, clonedVoice: false, label: "" }, anchor: null, start: 0,
    trimIn: 0, trimOut: null, gainDb: -6, fadeIn: 0, fadeOut: 0, duck: kind !== "voice", loop: false, status: "ok" };
}

function film(sound?: Record<string, unknown>): StoryboardProject {
  return {
    id: "p1", name: "Film", revision: 2, captions: [], batches: [],
    plan: { brief: "", filmSeconds: null },
    defaults: { exportPreset: "16:9", resolution: "720p", width: 1280, height: 720, fps: 24 },
    references: { styles: [], places: [], characters: [] },
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, ...(sound ? { sound } : {}) },
    audio: [clip("v", "voice"), clip("m", "music"), clip("b", "sfx", "ambience"), clip("e", "sfx")],
    shots: [shot("s1", { rmsDb: -30, peakDb: -20, music: false }), shot("s2", { rmsDb: -20, peakDb: -10, music: true })],
  } as unknown as StoryboardProject;
}

const story = { op: vi.fn(async () => true), reload: vi.fn(async () => undefined), busy: false } as unknown as UseStoryboardResult;

describe("soundLogic", () => {
  it("fills the defaults for an older project", () => {
    expect(soundSettings(film())).toMatchObject({ levelClips: true, duckDb: 10, ambience: true, musicDb: 0 });
    expect(soundSettings(film({ musicDb: -4 })).musicDb).toBe(-4);
    expect(clampLayer(40)).toBe(12);
    expect(clampLayer(-30.4)).toBe(-24);
    expect(dbText(3)).toBe("+3 dB");
    expect(dbText(-6)).toBe("-6 dB");
  });

  it("reads music muted, kept, and never on the owner's own footage", () => {
    const p = film();
    expect(clipMusic(p.shots[0])).toBeNull();
    expect(clipMusic(p.shots[1])).toBe("muted");
    expect(clipMusic({ ...p.shots[1], keepClipMusic: true })).toBe("kept");
    const own = { ...p.shots[1], takes: [{ ...p.shots[1].takes[0], origin: "upload" as const }] };
    expect(clipMusic(own)).toBeNull();
    expect(bedCount(p)).toBe(1);
  });

  it("gives a shot's sound the levelling and the clip layer, as the export does", () => {
    const p = film({ clipDb: -2 });
    expect(levelGainDb({ rmsDb: -30, peakDb: -20 })).toBe(6);
    expect(levelGainDb({ rmsDb: -47, peakDb: -30 })).toBe(12);
    expect(levelGainDb({ rmsDb: -30, peakDb: -3 })).toBe(2);
    expect(levelGainDb(null)).toBe(0);
    expect(nativeDbFor(p, p.shots[0])).toBe(4);
    expect(nativeDbFor(p, p.shots[1])).toBe(-Infinity);
    expect(nativeDbFor(film({ levelClips: false }), p.shots[0])).toBe(0);
    expect(nativeDbFor(p, { ...p.shots[0], nativeSoundDb: -60 })).toBe(-60);
  });

  it("adds each layer's volume to its clips only", () => {
    const p = film({ dialogueDb: 2, ambienceDb: -3, musicDb: -5 });
    expect(p.audio.map((c) => layerGainDb(p, c))).toEqual([-4, -11, -9, -6]);
  });
});

describe("the rest dialog's sound step", () => {
  const plan = (step: Record<string, unknown>): RestPlan => ({ steps: [{ id: "timeline", state: "todo", ...step }], current: "timeline" } as RestPlan);

  it("lists the beds after the lines and before the music", () => {
    const rows = restRows(plan({ lines: 2, ambience: 3, ambienceFrom: "model", music: true }), film(), 60);
    expect(rows.map((r) => r.work.kind)).toEqual(["lines", "ambience", "music"]);
    expect(rows[1].work).toEqual({ kind: "ambience", n: 3, from: "model" });
    expect(restNeeds(rows.slice(0, 2)).writer).toBe(false);
  });

  it("lists beds cut from the clips, and the music alone as before", () => {
    expect(restRows(plan({ ambience: 1, ambienceFrom: "clips", music: false }), film(), 60).map((r) => r.work))
      .toEqual([{ kind: "ambience", n: 1, from: "clips" }]);
    expect(restRows(plan({}), film(), 60).map((r) => r.work.kind)).toEqual(["music"]);
  });
});

describe("the sound parts", () => {
  it("renders the four layers and the switches", () => {
    const html = renderToStaticMarkup(<SoundLayersCard story={story} project={film({ musicDb: -4 })} disabled={false} />);
    for (const word of ["Sound layers", "Speech", "Clip sound", "Ambience", "Music", "-4 dB", "Even out each clip", "10 dB quieter", "One ambience bed"]) {
      expect(html).toContain(word);
    }
  });

  it("notes a clip's music with Keep its sound, and Mute it again once kept", () => {
    const p = film();
    const muted = renderToStaticMarkup(<ClipMusicNote shot={p.shots[1]} disabled={false} onKeep={() => undefined} />);
    expect(muted).toContain("its sound is muted in the film");
    expect(muted).toContain("Keep its sound");
    const kept = renderToStaticMarkup(<ClipMusicNote shot={{ ...p.shots[1], keepClipMusic: true }} disabled={false} onKeep={() => undefined} />);
    expect(kept).toContain("Mute it again");
    expect(renderToStaticMarkup(<ClipMusicNote shot={p.shots[0]} disabled={false} onKeep={() => undefined} />)).toBe("");
  });
});
