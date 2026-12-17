/**
 * Lines said in the clip (D0260), without a DOM: which lines the clip says (the speaker in the picture, not moved to a
 * voice), the lines a voice still speaks, a clip heard not to say its lines with its two buttons, the cast's voice
 * words, the Voice card's count, Export's check and the music mute left off for a speaking clip.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
vi.mock("../voicesApi", () => ({
  getLinesState: vi.fn(async () => ({ total: 0, left: 0, speech: null, jobs: [] })),
  speakLines: vi.fn(),
  getSpeakJob: vi.fn(),
  cancelSpeakJob: vi.fn(),
  suggestVoices: vi.fn(),
}));

import type { UseStoryboardResult } from "../../useStoryboard";
import { flowLines } from "../../flow/export/exportCheckLogic";
import { clipMusic, nativeDbFor } from "../../sound/soundLogic";
import { CharacterVoice } from "../CharacterVoice";
import { ClipLinesNote } from "../ClipLinesNote";
import { ShotLines } from "../ShotLines";
import { SpokenLinesCard } from "../SpokenLinesCard";
import { lineCarried, lineInClip, lineState, linesInClip, linesLeft, linesUnheard } from "../voicesLogic";

function shot(id: string, refs: string[], lines: StoryboardShot["lines"], take?: Partial<StoryboardShot["takes"][number]>): StoryboardShot {
  return {
    id, order: id === "s1" ? 0 : 1, title: id, status: "idle", stillPrompt: "", motionPrompt: "", referenceImages: refs, startFrom: "generate",
    endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1,
    takes: take ? [{ id: `t-${id}`, still: "a.png", clip: "a.mp4", hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "batch", basis: null, ...take }] : [],
    activeTake: take ? `t-${id}` : null,
    transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false, lines,
  } as unknown as StoryboardShot;
}

function film(said?: { ok: boolean | null; heard: string }): StoryboardProject {
  const speech = said ? { lines: [{ id: "l1", text: "You came back." }], heard: said.heard, wordError: said.ok ? 0 : 0.9, ok: said.ok, spans: [[0.4, 1.5]] as [number, number][], tries: 2 } : null;
  return {
    id: "p1", name: "Film", revision: 2, captions: [], batches: [], audio: [],
    plan: { brief: "", filmSeconds: null },
    defaults: { exportPreset: "16:9", resolution: "720p", width: 1280, height: 720, fps: 24, voice: "am_michael" },
    export: {},
    references: {
      styles: [], places: [],
      characters: [
        { id: "k1", name: "Iris", description: "an elderly woman", images: [], voice: "af_bella", voiceDescription: null },
        { id: "k2", name: "Jonah", description: "a man", images: [], voice: null },
      ],
    },
    shots: [
      shot("s1", ["k1", "k2"], [
        { id: "l1", text: "You came back.", speaker: "k1", clipId: null, voiceUsed: null },
        { id: "l2", text: "The storm passed.", speaker: null, clipId: null, voiceUsed: null },
      ], said ? { speech, sound: { rmsDb: -30, peakDb: -10, heldNotes: 9, music: true } } : undefined),
      shot("s2", ["k2"], [{ id: "l3", text: "The sea is home.", speaker: "k1", clipId: null, voiceUsed: null }]),
    ],
  } as unknown as StoryboardProject;
}

const story = { op: vi.fn(async () => true), reload: vi.fn(async () => undefined), busy: false } as unknown as UseStoryboardResult;

describe("which lines the clip says", () => {
  it("says the lines of the people in the picture, before and after the clip is made", () => {
    const before = film();
    const [l1, l2] = before.shots[0].lines!;
    expect(lineInClip(before, before.shots[0], l1)).toBe(true);
    expect(lineInClip(before, before.shots[0], l2)).toBe(false); // the narrator
    expect(lineInClip(before, before.shots[1], before.shots[1].lines![0])).toBe(false); // Iris is off screen
    expect(linesInClip(before)).toBe(1);
    expect(linesLeft(before)).toBe(2);
    const after = film({ ok: true, heard: "You came back." });
    expect(lineCarried(after.shots[0], after.shots[0].lines![0])).toBe(true);
    expect(lineState(after, after.shots[0].lines![0], after.shots[0])).toBe("inClip");
    const moved = { ...l1, useVoice: true };
    expect(lineCarried(after.shots[0], moved)).toBe(false);
    expect(lineInClip(after, after.shots[0], { ...l1, text: "Reworded." })).toBe(false); // a voice speaks it until remade
  });

  it("marks a line said in the clip on Shots", () => {
    const p = film({ ok: true, heard: "You came back." });
    const html = renderToStaticMarkup(<ShotLines story={story} project={p} shot={p.shots[0]} number={1} />);
    expect(html).toContain("Said in the clip");
  });
});

describe("a clip that did not say its lines", () => {
  it("warns on the shot with Speak it with a voice instead and Remake clip", () => {
    const p = film({ ok: false, heard: "Thank you." });
    expect(linesUnheard(p.shots[0]).map((l) => l.id)).toEqual(["l1"]);
    const onVoice = vi.fn();
    const html = renderToStaticMarkup(<ClipLinesNote shot={p.shots[0]} disabled={false} onVoice={onVoice} onRemake={() => undefined} />);
    expect(html).toContain("It was heard as: &quot;Thank you.&quot;");
    expect(html).toContain("Speak it with a voice instead");
    expect(html).toContain("Remake clip");
    const fine = film({ ok: true, heard: "You came back." });
    expect(renderToStaticMarkup(<ClipLinesNote shot={fine.shots[0]} disabled={false} onVoice={onVoice} onRemake={() => undefined} />)).toBe("");
  });

  it("is a warning in Export's check, with the way to Clips", () => {
    const p = film({ ok: false, heard: "" });
    const guide = { readiness: { stops: [], worthFixing: [] }, quality: { draftShots: [], target: { width: 1, height: 1 } }, stages: { stages: [] }, unheard: ["s1"] };
    const lines = flowLines(p, { total: 8, shots: [] }, guide as never);
    expect(lines).toContainEqual({ id: "unheard", shotIds: ["s1"], numbers: [1] });
  });
});

describe("the mix and the cards", () => {
  it("never mutes a speaking clip for music and levels it to the lines' level", () => {
    const p = film({ ok: true, heard: "You came back." });
    expect(clipMusic(p.shots[0])).toBeNull();
    expect(nativeDbFor(p, p.shots[0])).toBe(9); // -30 to -14 is +16, held under the -1 dBFS peak ceiling
    const moved = { ...p.shots[0], lines: p.shots[0].lines!.map((l) => ({ ...l, useVoice: true })) } as StoryboardShot;
    expect(clipMusic(moved)).toBe("muted");
  });

  it("counts the lines said in the clips on the Voice card", () => {
    const p = film({ ok: true, heard: "You came back." });
    const html = renderToStaticMarkup(<SpokenLinesCard story={story} project={p} disabled={false} playheadS={0} onAdd={() => undefined} />);
    expect(html).toContain("in the clips by the people in the picture"); expect(html).toContain("lines-in-clip");
    expect(html).toContain("to speak.");
  });

  it("asks on Cast how a character sounds in the clips", () => {
    const p = film();
    const html = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={p.references.characters[0]} name="Iris" />);
    expect(html).toContain("How Iris sounds in the clips");
    expect(html).toContain("Automatic: read from the look");
  });
});
