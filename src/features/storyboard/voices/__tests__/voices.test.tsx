/**
 * One voice per character (B1489), without a DOM: the voice each line is spoken with, whether a line is spoken or
 * stale, the lines left, a character's sample line, shared voices, the rest dialog's lines row, and the cast, shot and
 * timeline parts rendered once. Translations and the API are stand-ins.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { RestPlan } from "../../../../api/storyboardLead";
import type { StoryboardProject } from "../../../../types";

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
import { restNeeds, restRows } from "../../flow/rest/restLogic";
import { CharacterVoice } from "../CharacterVoice";
import { PickVoices } from "../PickVoices";
import { ShotLines } from "../ShotLines";
import { SpokenLinesCard } from "../SpokenLinesCard";
import { allLines, lineState, linesBackToClip, linesLeft, sampleLine, sharedVoices, speakersWithoutVoice, voiceForLine } from "../voicesLogic";

function film(): StoryboardProject {
  return {
    id: "p1", name: "Film", revision: 2, captions: [], batches: [],
    plan: { brief: "", filmSeconds: null },
    defaults: { exportPreset: "16:9", resolution: "720p", width: 1280, height: 720, fps: 24, voice: "am_michael" },
    references: {
      styles: [],
      places: [],
      characters: [
        { id: "k1", name: "Mara", description: "a woman", images: [], voice: "af_bella" },
        { id: "k2", name: "Tom", description: "a man", images: [], voice: null },
      ],
    },
    audio: [
      { id: "a1", kind: "voice", source: { path: "media/audio/a1.wav", hash: null, measuredSeconds: 1.2, clonedVoice: false, label: "Mara" }, anchor: { shotId: "s1", offset: 0.3 }, start: null, trimIn: 0, trimOut: null, gainDb: 0, fadeIn: 0, fadeOut: 0, duck: false, loop: false, status: "ok" },
    ],
    shots: [
      {
        id: "s1", order: 0, title: "Door", status: "idle", stillPrompt: "a door", motionPrompt: "", referenceImages: [], startFrom: "generate",
        endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1, takes: [], activeTake: null,
        transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
        lines: [
          { id: "l1", text: "Who is there?", speaker: "k1", clipId: "a1", voiceUsed: "af_bella" },
          { id: "l2", text: "Only me.", speaker: "k2", clipId: null, voiceUsed: null },
          { id: "l3", text: "The door opened.", speaker: null, clipId: null, voiceUsed: null },
        ],
      },
    ],
  } as unknown as StoryboardProject;
}

const story = { op: vi.fn(async () => true), reload: vi.fn(async () => undefined), busy: false } as unknown as UseStoryboardResult;

describe("voicesLogic", () => {
  it("speaks a line with its speaker's voice, else the narrator's", () => {
    const p = film();
    expect(voiceForLine(p, { speaker: "k1" })).toBe("af_bella");
    expect(voiceForLine(p, { speaker: "k2" })).toBe("am_michael"); // no voice yet: the narrator's until one is picked
    expect(voiceForLine(p, { speaker: null })).toBe("am_michael");
  });

  it("reads spoken, stale and unspoken lines", () => {
    const p = film();
    const [l1, l2, l3] = p.shots[0].lines!;
    expect(lineState(p, l1)).toBe("spoken");
    expect(lineState(p, l2)).toBe("unspoken");
    expect(lineState(p, l3)).toBe("unspoken");
    expect(linesLeft(p)).toBe(2);
    p.references.characters[0].voice = "af_heart";
    expect(lineState(p, l1)).toBe("stale");
    expect(linesLeft(p)).toBe(3);
    p.audio[0].status = "missing";
    expect(lineState(p, l1)).toBe("unspoken");
  });

  it("finds the sample line, the speakers without a voice and shared voices", () => {
    const p = film();
    expect(allLines(p)).toHaveLength(3);
    expect(sampleLine(p, p.references.characters[0], "Hello")).toBe("Who is there?");
    expect(sampleLine(p, { id: "k9", name: "X" }, "Hello")).toBe("Hello");
    expect(speakersWithoutVoice(p).map((r) => r.id)).toEqual(["k2"]);
    expect(sharedVoices(p)).toEqual([]);
    p.references.characters[1].voice = "af_bella";
    expect(sharedVoices(p)).toEqual([["Mara", "Tom"]]);
  });
});

describe("Do the rest: the sound step's lines", () => {
  const rest = (step: RestPlan["steps"][number]): RestPlan => ({ current: "timeline", steps: [step] });

  it("lists the lines before the music, and needs no writer for them", () => {
    const rows = restRows(rest({ id: "timeline", state: "todo", lines: 2, music: true, speech: null }), film(), 30);
    expect(rows.map((r) => r.work.kind)).toEqual(["lines", "music"]);
    const only = restRows(rest({ id: "timeline", state: "todo", lines: 2, music: false, speech: null }), film(), 30);
    expect(only.map((r) => r.work.kind)).toEqual(["lines"]);
    expect(restNeeds(only).writer).toBe(false);
  });

  it("says the lines stay silent when no voice is ready", () => {
    const rows = restRows(rest({ id: "timeline", state: "skipped", lines: 2, music: false, speech: "No voice is ready." }), film(), 30);
    expect(rows).toEqual([{ step: "timeline", work: { kind: "lines", n: 2, speech: "No voice is ready." } }]);
  });
});

describe("the parts", () => {
  it("shows a character's voice with Hear it", () => {
    const p = film();
    const html = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={p.references.characters[0]} name="Mara" />);
    expect(html).toContain("Hear it");
    expect(html).toContain("Lines Mara says off screen use this voice.");
    const none = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={p.references.characters[1]} name="Tom" />);
    expect(none).toContain("Automatic: picked when the lines are spoken");
    expect(none).toMatch(/<button[^>]*disabled[^>]*>.*Hear it/);
  });

  it("lists a shot's lines with who says them and their state", () => {
    const p = film();
    const html = renderToStaticMarkup(<ShotLines story={story} project={p} shot={p.shots[0]} number={1} />);
    expect(html).toContain("Spoken lines");
    expect(html).toContain("Narrator");
    expect(html).toContain("Who is there?");
    expect(html).toContain("Spoken");
    expect(html).toContain("Not spoken yet");
    expect(html).toContain("Add a line");
  });

  it("is the one Voice card on Timeline: Speak the lines when there are lines, a library line at the playhead always", () => {
    const p = film();
    const card = (project: StoryboardProject) =>
      renderToStaticMarkup(<SpokenLinesCard story={story} project={project} disabled={false} playheadS={4} onAdd={() => undefined} />);
    const html = card(p);
    expect(html).toContain(">Voice</h3>");
    expect(html).toContain("2 of 3 lines still to speak.");
    expect(html).toContain("off screen are spoken by a voice");
    expect(html).toContain("Speak the lines");
    expect(html).toContain("Add a line at 0:04");
    const none = { ...p, shots: [{ ...p.shots[0], lines: [] }] } as StoryboardProject;
    const empty = card(none);
    expect(empty).not.toContain("Speak the lines");
    expect(empty).toContain("No shot has a spoken line yet.");
    expect(empty).toContain("Add a line at 0:04");
  });

  it("warns with Open the shots when lines run past the film's end, never only \"All lines are spoken\" (D0257)", () => {
    const p = film();
    const late = { ...story, guide: { lines: { pastShot: ["s1"], pastEnd: 2, cutSeconds: 3.5 } } } as unknown as UseStoryboardResult;
    const html = renderToStaticMarkup(
      <SpokenLinesCard story={late} project={p} disabled={false} playheadS={0} onAdd={() => undefined} onOpenShots={() => undefined} />);
    expect(html).toContain('data-testid="lines-late"');
    expect(html).toContain("past the end of the film, so 3.5 s of speech is cut off");
    expect(html).toContain("Open the shots");
    const fits = { ...story, guide: { lines: { pastShot: [], pastEnd: 0, cutSeconds: 0 } } } as unknown as UseStoryboardResult;
    expect(renderToStaticMarkup(<SpokenLinesCard story={fits} project={p} disabled={false} playheadS={0} onAdd={() => undefined} />))
      .not.toContain("lines-late");
  });

  it("offers Pick voices for me while a character has none", () => {
    const html = renderToStaticMarkup(<PickVoices story={story} project={film()} />);
    expect(html).toContain("Pick voices for me");
    expect(html).not.toMatch(/<button[^>]*disabled/);
  });
});

describe("bug N: no voice fits", () => {
  it("says so on the card, with Keep in the clip for a line moved to a voice the clip can say", () => {
    const p = film();
    p.shots[0].referenceImages = ["k2"];
    p.shots[0].lines![1] = { ...p.shots[0].lines![1], useVoice: true };
    const tom = p.references.characters[1];
    const noFit = { refId: "k2", gender: "male" as const, age: "old" as const };
    const html = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={tom} name="Tom" noFit={noFit} />);
    expect(html).toContain("No voice here sounds like Tom");
    expect(html).toContain("Keep Tom&#x27;s lines in the clip");
    expect(linesBackToClip(p, "k2")).toEqual([{ shotId: "s1", lineIds: ["l2"] }]);
    // Off screen (not in the picture): the note, no Keep button.
    p.shots[0].referenceImages = [];
    const off = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={tom} name="Tom" noFit={noFit} />);
    expect(off).toContain("No voice here sounds like Tom");
    expect(off).not.toContain("in the clip</button>");
    const fine = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={tom} name="Tom" />);
    expect(fine).not.toContain("No voice here sounds like");
  });

  it("a voice made from words: Hear it waits for the lines, and two such characters do not share one voice", () => {
    const p = film();
    p.references.characters[0].voice = "design";
    p.references.characters[1].voice = "design";
    const html = renderToStaticMarkup(<CharacterVoice story={story} project={p} reference={p.references.characters[0]} name="Mara" />);
    expect(html).toContain("a voice made from these words");
    expect(html).toMatch(/<button[^>]*disabled[^>]*>.*Hear it/);
    expect(sharedVoices(p)).toEqual([]);
  });
});
