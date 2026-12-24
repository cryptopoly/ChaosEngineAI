import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardReference, StoryboardShot } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
// The Song section is its own work; a stand-in shows when the step offers it.
vi.mock("../../../song/SongPanel", async () => {
  const { createElement } = await import("react");
  return { SongPanel: () => createElement("div", { "data-song-panel": true }, "Song") };
});

import { LeadHoldProvider } from "../../../lead/LeadHold";
import { MusicVideoListProvider } from "../../../projectRoute";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { ShotsStep } from "../../ShotsStep";
import type { FlowStepProps } from "../../stepProps";
import { LengthCard } from "../LengthCard";
import { ShotRow } from "../ShotRow";
import {
  castIdsOf,
  filmTotal,
  lengthState,
  movedOrder,
  noWordsYet,
  rewriteEdit,
  shotCapOf,
  spreadLengths,
  toggledCast,
} from "../shotsLogic";

const noop = () => undefined;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function character(id: string, name: string, extra: Partial<StoryboardReference> = {}): StoryboardReference {
  return { id, name, description: `${name}'s look`, images: [], ...extra } as StoryboardReference;
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 4, revision: 4, id: "0123456789abcdef", name: "Elara", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [], styles: [] }, shots: [], audio: [],
    plan: { brief: "A one-minute fantasy trailer", filmSeconds: 60 },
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

function step(p: StoryboardProject, hold: string | null = null, songList = false) {
  const props = {
    story: story(p), project: p, timeline: { total: 4, shots: [] } as unknown as FlowStepProps["timeline"], guide: null,
    deps: { imageGallery: [], videoGallery: [], imageModels: [], videoModels: [], chat: {} },
    render: {} as FlowStepProps["render"], onTab: noop, onOpenShot: noop,
    focus: { shotId: null, onFocused: noop, editRequest: null, onEditRequestHandled: noop },
    leadCard: null, overview: {} as FlowStepProps["overview"],
  } as FlowStepProps;
  return renderToStaticMarkup(
    <LeadHoldProvider value={hold}>
      <MusicVideoListProvider value={songList}><ShotsStep {...props} /></MusicVideoListProvider>
    </LeadHoldProvider>,
  );
}

describe("Shots step rules", () => {
  it("judges the length within a second, as the step bar does", () => {
    const shots = [shot("a", { seconds: 6 }), shot("b", { seconds: 5.5 })];
    expect(filmTotal(shots)).toBe(11.5);
    expect(lengthState(shots, null).verdict).toBe("none");
    expect(lengthState(shots, 12).verdict).toBe("match");
    expect(lengthState(shots, 60)).toMatchObject({ verdict: "short", diff: 48.5 });
    expect(lengthState(shots, 10)).toMatchObject({ verdict: "long", diff: -1.5 });
  });

  it("spreads the missing seconds over the shortest shots, never past the cap", () => {
    // The owner's film: 8 shots of 46 s for 1 minute.
    const shots = [6, 5, 6, 5, 6, 6, 6, 6].map((seconds, i) => shot(`s${i}`, { seconds }));
    const { seconds, left } = spreadLengths(shots, 60, 10);
    expect(left).toBe(0);
    const after = shots.map((s) => seconds[s.id] ?? s.seconds);
    expect(after.reduce((a, b) => a + b, 0)).toBe(60);
    expect(Math.max(...after)).toBeLessThanOrEqual(10);
    expect(Math.max(...after) - Math.min(...after)).toBeLessThanOrEqual(0.5);
  });

  it("stops at the cap and at 2 s, keeps locked shots, and says what is left", () => {
    const capped = spreadLengths([shot("a", { seconds: 4 }), shot("b", { seconds: 4, locked: true })], 30, 5);
    expect(capped).toEqual({ seconds: { a: 5 }, left: 21 });
    const long = spreadLengths([shot("a", { seconds: 3 }), shot("b", { seconds: 9 })], 4, 10);
    expect(long.seconds).toEqual({ a: 2, b: 2 });
    expect(Math.abs(long.left)).toBe(0);
    const floor = spreadLengths([shot("a", { seconds: 3 }), shot("b", { seconds: 3 })], 2, 10);
    expect(floor).toEqual({ seconds: { a: 2, b: 2 }, left: -2 });
  });

  it("reads who is in a shot, toggles one, moves shots and keeps the cap", () => {
    const elara = character("c1", "Elara");
    const beast = character("c2", "Beast", { inEveryShot: true } as Partial<StoryboardReference>);
    const p = project({ references: { characters: [elara, beast], places: [], styles: [] } });
    expect(castIdsOf(p, shot("a", { referenceImages: ["c1"] }))).toEqual(["c1", "c2"]);
    expect(castIdsOf(p, shot("a", { castOut: ["c2"] }))).toEqual([]);
    expect(toggledCast(["c1", "c2"], "c2")).toEqual(["c1"]);
    expect(toggledCast(["c1"], "c2")).toEqual(["c1", "c2"]);
    expect(movedOrder(["a", "b", "c"], "c", -1)).toEqual(["a", "c", "b"]);
    expect(movedOrder(["a", "b", "c"], "a", -1)).toEqual(["a", "b", "c"]);
    expect(shotCapOf(undefined)).toBe(10);
    expect(shotCapOf({ seconds: 4 })).toBe(4);
  });

  it("Use this applies the rewritten words and the cast, never the length", () => {
    const before = shot("a", { title: "Forest", stillPrompt: "Elara among trees", motionPrompt: "push in", seconds: 6, referenceImages: ["c1"] });
    expect(rewriteEdit(before, { title: "Forest", stillPrompt: "Low and wide: Elara small among giant trees", motionPrompt: "push in", referenceImages: ["c1"] }))
      .toEqual({ shotId: "a", stillPrompt: "Low and wide: Elara small among giant trees" });
    expect(rewriteEdit(before, { title: "Forest", stillPrompt: "Elara among trees", motionPrompt: "push in", referenceImages: ["c1", "c2"] }))
      .toEqual({ shotId: "a", referenceImages: ["c1", "c2"] });
    expect(rewriteEdit(before, { title: "Forest", stillPrompt: "Elara among trees", motionPrompt: "", referenceImages: ["c1"] })).toBeNull();
  });
});

describe("Shots step screen", () => {
  it("with no shots offers Suggest shots and Add a shot by hand, with no cast warning before any shot exists (STUDIO-19)", () => {
    const html = step(project());
    expect(html).toContain("No shots yet. The writer can suggest them from the brief, the length (60 s)");
    expect(html).toContain("Suggest shots");
    expect(html).toContain("Add a shot by hand");
    expect(html).not.toContain("There is no cast yet.");
    expect(html).not.toContain("data-song-panel");
  });

  it("without a brief Suggest waits for one and points to Overview", () => {
    const html = step(project({ plan: { brief: "", filmSeconds: 30 } }));
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>.*Suggest shots/);
    expect(html).toContain("Go to Overview");
  });

  it("shows the length against the film with Spread, each row's fields, cast chips, Extend and the blank mark", () => {
    const elara = character("c1", "Elara");
    const p = project({
      references: { characters: [elara], places: [], styles: [] },
      shots: [
        shot("a", { title: "The Silent Forest", stillPrompt: "Elara among carved trees", motionPrompt: "Slow push in", seconds: 6, referenceImages: ["c1"] }),
        shot("b", { title: "Forest (more)", startFrom: "previous-shot", seconds: 5, referenceImages: ["c1"] }),
        shot("c", { seconds: 10 }),
      ],
    });
    const html = step(p);
    expect(html).toContain("21 s of 60 s");
    expect(html).toContain("39 s short.");
    expect(html).toContain("Spread 39 s over the shots");
    expect(html).toContain("Redo all shots");
    expect(html).toContain("What we see");
    expect(html).toContain("What moves");
    expect(html).toContain("Carries on from the end of shot 1.");
    expect(html).toContain("Its picture is the last frame of shot 1.");
    expect(html).toMatch(/aria-pressed="true"[^>]*>.*?Elara/);
    expect(html).toContain("No words yet, so this shot cannot be made.");
    expect(html).toContain("10 s is the longest clip at this film&#x27;s size.");
    expect(html).toContain("Rewrite");
    expect(html).toContain("Extend");
    expect(html).toContain('aria-label="Move shot 1 up"');
    expect(html).not.toContain("Use these shots");
  });

  it("a film whose shot list is a music video's has the Song section before a song is attached (ST-2)", () => {
    expect(step(project(), null, true)).toContain("data-song-panel");
  });

  it("a film cut to a song keeps its Song section and no length target", () => {
    const html = step(project({ song: { path: "media/song.wav" } as StoryboardProject["song"], shots: [shot("a", { stillPrompt: "x", seconds: 4.4 })] }));
    expect(html).toContain("data-song-panel");
    expect(html).not.toContain("Spread");
    // The length of the film, not of its clips, which overlap the cuts (SF-21).
    expect(html).toContain("1 shot, 4 s");
  });

  it("while the lead holds the chat model the writer's buttons wait", () => {
    const p = project({ shots: [shot("a", { stillPrompt: "x" })] });
    const html = step(p, "The project lead is working on this film.");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="The project lead is working on this film."[^>]*>.*?Redo all shots/);
  });

  it("a kept list from the project lead can be used or discarded", () => {
    const p = project({ proposal: { shots: [{ title: "A", stillPrompt: "a", motionPrompt: "", seconds: 5 }], note: "", model: "m", seconds: 1, sawPictures: false } });
    const html = step(p);
    expect(html).toContain("The writer wrote 1 shot for this film.");
    expect(html).toContain("Use them");
  });

  it("a row without a cast says where to add one", () => {
    const p = project({ shots: [shot("a", { stillPrompt: "x" })] });
    const html = renderToStaticMarkup(
      <ShotRow story={story(p)} project={p} shot={p.shots[0]} number={1} cap={6} canAsk={false} hold={null} onModelMissing={noop} />,
    );
    expect(html).toContain("No cast. Add characters in Cast to choose them here.");
    expect(html).toContain("4 s");
  });
});

describe("a locked shot (FE-1)", () => {
  const p = project({ shots: [shot("a", { locked: true, stillPrompt: "a gate" }), shot("b", { stillPrompt: "a lamp" })] });
  const row = (n: number, over: { hold?: string; batch?: unknown } = {}) => renderToStaticMarkup(
    <ShotRow story={{ ...story(p), batch: over.batch ?? null } as UseStoryboardResult} project={p} shot={p.shots[n]} number={n + 1} cap={6}
      canAsk hold={over.hold ?? null} onModelMissing={noop} />,
  );
  const unlock = (html: string) => html.match(/<button[^>]*>(?:<svg(?:(?!<\/button>).)*<\/svg>)?Unlock this shot<\/button>/)?.[0] ?? null;
  const run = (state: string, shotId: string) => ({ id: "r", what: "both", state, results: [{ shotId, kind: "clip", state: "queued" }] });

  it("offers Unlock while its other controls are off; an open shot has none", () => {
    expect(unlock(row(0))).not.toBeNull();
    expect(unlock(row(0))).not.toContain("disabled");
    expect(row(0)).toMatch(/aria-label="What we see in shot 1"[^>]*disabled|disabled=""[^>]*aria-label="What we see in shot 1"/);
    expect(unlock(row(1))).toBeNull();
  });

  it("is off with the reason while the lead works or a run is making it", () => {
    expect(unlock(row(0, { hold: "The lead is working." }))).toContain("disabled");
    expect(row(0, { hold: "The lead is working." })).toContain("The lead is working.</span>");
    expect(unlock(row(0, { batch: run("running", "a") }))).toContain("disabled");
    expect(row(0, { batch: run("running", "a") })).toContain("Wait for the shots being made.");
    expect(unlock(row(0, { batch: run("running", "b") }))).not.toContain("disabled");
    expect(unlock(row(0, { batch: run("paused", "a") }))).not.toContain("disabled");
  });
});

describe("Spread on the length card (review m8)", () => {
  const card = (shots: StoryboardShot[], target: number, cap: number) =>
    renderToStaticMarkup(<LengthCard story={story(project({ shots }))} shots={shots} target={target} cap={cap} actions={null} />);

  it("is not offered when every shot is at its longest, and says what to do instead", () => {
    const html = card([shot("a", { seconds: 10 }), shot("b", { seconds: 10 })], 30, 10);
    expect(html).not.toContain("Spread");
    expect(html).toContain("Every shot is at its longest (10 s). Add a shot or extend one to make the film longer.");
  });

  it("names the shots with a clip it would stretch", () => {
    const made = shot("a", { seconds: 4, takes: [{ id: "t1", clip: "media/a.mp4" } as StoryboardShot["takes"][number]], activeTake: "t1" });
    const html = card([made, shot("b", { seconds: 4 })], 30, 10);
    expect(html).toContain("Spread 22 s over the shots");
    expect(html).toContain("Spreading changes the length of 1 shot that has a clip: make its clip again afterwards.");
    expect(card([shot("a", { seconds: 4 }), shot("b", { seconds: 4 })], 30, 10)).not.toContain("Spreading changes");
  });
});

describe("one count of shots with no words, and Extend shots (review m6, m7)", () => {
  it("counts an Extend shot with no words, as the step bar does, and never the owner's footage", () => {
    expect(noWordsYet(shot("a", { startFrom: "previous-shot" }))).toBe(true);
    expect(noWordsYet(shot("b", { startFrom: "previous-shot", motionPrompt: "the boat drifts" }))).toBe(false);
    expect(noWordsYet(shot("c", { startFrom: "upload" }))).toBe(false);
  });

  it("an Extend shot's row says which shot it starts from, not that it has no picture yet", () => {
    const p = project({
      shots: [shot("a", { stillPrompt: "a harbour", motionPrompt: "waves" }), shot("b", { startFrom: "previous-shot", motionPrompt: "the boat drifts" })],
    });
    const html = step(p);
    expect(html).toContain("From shot 1");
    expect(html.match(/No picture yet/g)).toHaveLength(1);
    expect(html).not.toContain("No words yet");
  });
});
