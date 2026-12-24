import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  StoryboardGuideAction,
  StoryboardProject,
  StoryboardShot,
  StoryboardStage,
  StoryboardStageId,
  StoryboardStageStatus,
  StoryboardStages,
} from "../../../../types";
import { mountHook } from "../../__tests__/hookRunner";
import { isMusicVideo, isProjectTab, markMusicVideo, MUSIC_VIDEO_KEY, PROJECT_TABS, useMusicVideoList } from "../../projectRoute";
import { PROJECT_TEMPLATES, templateById } from "../../projectTemplates";
import { scoreLine } from "../ScoreAction";
import { batchArgs, batchRuns, currentStage, destinationOf, focusSongSection, opensSongSection, railStages, shownStage, visibleStages } from "../stageLogic";

/** Every action code the backend sends (`StoryboardGuideAction`). */
const ACTIONS: StoryboardGuideAction[] = [
  "attach-song", "open-cast", "cut-plan", "plan-shots", "open-storyboard", "watch-batch", "resume-batch", "retry-failed",
  "make-drafts", "make-missing", "make-final", "choose-final", "make-clips", "remake-stale", "assign-vocals",
  "make-lipsync", "open-coverage", "open-mixer", "make-score", "open-check", "export", "real-speed", "unlock", "lengthen", "shorten",
  "open-style", "open-shots", "make-pictures",
];

function stage(id: StoryboardStageId, status: StoryboardStageStatus, extra: Partial<StoryboardStage> = {}): StoryboardStage {
  return { id, applies: true, optional: false, status, message: `${id} sentence`, action: null, ...extra };
}

/** A film with no song: the backend marks Song and Lip sync as not applying. */
function filmStages(current: StoryboardStageId | null, overrides: Partial<Record<StoryboardStageId, Partial<StoryboardStage>>> = {}): StoryboardStages {
  const base: StoryboardStage[] = [
    stage("overview", "done"),
    stage("song", "not-started", { applies: false, optional: true, action: "attach-song" }),
    stage("style", "not-started", { optional: true, action: "open-style" }),
    stage("cast", "not-started", { optional: true, action: "open-cast" }),
    stage("shots", "done"),
    stage("pictures", "not-started", { action: "make-pictures" }),
    stage("clips", "not-started", { action: "make-clips" }),
    stage("lipsync", "not-started", { applies: false, optional: true }),
    stage("timeline", "not-started", { optional: true, action: "open-mixer" }),
    stage("export", "not-started", { action: "open-check" }),
  ];
  return { current, stages: base.map((s) => ({ ...s, ...(overrides[s.id] ?? {}) })) };
}

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "p", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function made(id: string, pass: "draft" | "final", extra: Partial<StoryboardShot> = {}): StoryboardShot {
  const take = { id: `${id}-t`, still: "s.png", clip: "c.mp4", hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "generate" as const, basis: null, renderPass: pass };
  return shot(id, { status: "done", takes: [take] as unknown as StoryboardShot["takes"], activeTake: take.id, ...extra });
}

const quality = (staleShots: string[] = []) => ({ quality: { staleShots } as never });

describe("action code to destination", () => {
  it("sends every action code somewhere, and never to Overview", () => {
    for (const action of ACTIONS) {
      const to = destinationOf(action);
      expect(to.tab, action).not.toBe("overview");
      expect(isProjectTab(to.tab)).toBe(true);
    }
  });

  it("opens Shots for the song, the cut, the plan and every lip-sync code but the clips", () => {
    for (const action of ["attach-song", "cut-plan", "plan-shots", "open-shots", "assign-vocals", "open-coverage", "real-speed", "unlock", "lengthen", "shorten"] as const) {
      expect(destinationOf(action)).toEqual({ kind: "tab", tab: "shots" });
    }
  });

  it("opens Style, Cast, Pictures, Clips, the Timeline and Export for the matching codes", () => {
    expect(destinationOf("open-style")).toEqual({ kind: "tab", tab: "style" });
    expect(destinationOf("open-cast")).toEqual({ kind: "tab", tab: "cast" });
    expect(destinationOf("open-storyboard")).toEqual({ kind: "tab", tab: "pictures" });
    expect(destinationOf("watch-batch")).toEqual({ kind: "tab", tab: "pictures" });
    expect(destinationOf("watch-batch", "clips")).toEqual({ kind: "tab", tab: "clips" });
    expect(destinationOf("choose-final")).toEqual({ kind: "tab", tab: "clips" });
    expect(destinationOf("open-mixer")).toEqual({ kind: "tab", tab: "timeline" });
    expect(destinationOf("open-check")).toEqual({ kind: "tab", tab: "export" });
    expect(destinationOf("export")).toEqual({ kind: "tab", tab: "export" });
  });

  it("starts the run bar's batches, or resumes the paused one, on the step they belong to", () => {
    expect(destinationOf("resume-batch")).toEqual({ kind: "resume", tab: "pictures" });
    expect(destinationOf("resume-batch", "clips")).toEqual({ kind: "resume", tab: "clips" });
    expect(destinationOf("make-drafts")).toEqual({ kind: "batch", batch: "drafts", tab: "pictures" });
    expect(destinationOf("make-pictures")).toEqual({ kind: "batch", batch: "pictures", tab: "pictures" });
    expect(destinationOf("make-missing")).toEqual({ kind: "batch", batch: "missing", tab: "clips" });
    expect(destinationOf("make-clips")).toEqual({ kind: "batch", batch: "missing", tab: "clips" });
    expect(destinationOf("make-final")).toEqual({ kind: "batch", batch: "final", tab: "clips" });
    expect(destinationOf("remake-stale")).toEqual({ kind: "batch", batch: "stale", tab: "clips" });
    expect(destinationOf("retry-failed")).toEqual({ kind: "batch", batch: "failed-pictures", tab: "pictures" });
    expect(destinationOf("retry-failed", "clips")).toEqual({ kind: "batch", batch: "failed", tab: "clips" });
  });
});

describe("batch arguments", () => {
  const project = (shots: StoryboardShot[]) => ({ shots }) as Pick<StoryboardProject, "shots">;

  it("makes a picture for each shot that has none, with the film's picture model", () => {
    expect(batchArgs("pictures", project([shot("a"), made("b", "final")]), null)).toEqual({ what: "still", shotIds: ["a"], force: false, draft: false });
  });

  it("makes draft stills of the missing shots, like Make drafts", () => {
    expect(batchArgs("drafts", project([shot("a"), made("b", "final")]), null)).toEqual({ what: "still", shotIds: ["a"], force: false, draft: true });
  });

  it("makes the missing shots, or nothing when none is missing", () => {
    expect(batchArgs("missing", project([shot("a"), shot("b", { locked: true })]), null)).toEqual({ what: "both", shotIds: ["a"], force: false, draft: false });
    expect(batchArgs("missing", project([made("a", "final")]), null)).toBeNull();
  });

  it("Make the clips honours each shot's clip size: full-size shots in one run, draft-size clips after their pictures", () => {
    const shots = [
      shot("a", { clipSize: "draft" }), // no picture yet, draft-size clip
      shot("b", { clipSize: "full" }), // no picture yet, full-size clip
      made("c", "final", { clipSize: "draft", takes: [{ id: "c-t", still: "s.png", clip: null, hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "generate", basis: null, renderPass: "final" }] as unknown as StoryboardShot["takes"], status: "idle" }),
    ];
    expect(batchRuns("missing", project(shots), null)).toEqual([
      { what: "still", shotIds: ["a"], force: false, draft: false },
      { what: "clip", shotIds: ["a", "c"], force: false, draft: true },
      { what: "both", shotIds: ["b"], force: false, draft: false },
    ]);
    // Every shot at full size: one run, as before.
    expect(batchRuns("missing", project([shot("a", { clipSize: "full" })]), null)).toEqual([{ what: "both", shotIds: ["a"], force: false, draft: false }]);
    // Other batches are one run; nothing to make is no run.
    expect(batchRuns("pictures", project([shot("a")]), null)).toEqual([batchArgs("pictures", project([shot("a")]), null)]);
    expect(batchRuns("missing", project([made("a", "final")]), null)).toEqual([]);
  });

  it("runs the final pass on the kept drafts, else makes the missing shots at full size", () => {
    expect(batchArgs("final", project([made("a", "draft", { kept: true }), made("b", "draft")]), null)).toEqual({ what: "final", shotIds: ["a"], force: false, draft: false });
    expect(batchArgs("final", project([shot("a"), shot("b")]), null)).toEqual({ what: "both", shotIds: ["a", "b"], force: false, draft: false });
  });

  it("remakes stale shots (status or format), leaving locked ones out", () => {
    const shots = [made("a", "final", { status: "stale" }), made("b", "final"), made("c", "final", { status: "stale", locked: true })];
    expect(batchArgs("stale", project(shots), quality(["b"]))).toEqual({ what: "both", shotIds: ["a", "b"], force: false, draft: false });
  });

  const pictured = (id: string, over: Partial<StoryboardShot> = {}) =>
    made(id, "final", { takes: [{ id: `${id}-t`, still: "s.png", clip: null, hashes: {}, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "generate", basis: null, renderPass: "final" }] as unknown as StoryboardShot["takes"], ...over });

  it("Try them again on Pictures makes pictures only, and on Clips the clips at each shot's size (ST-6)", () => {
    const shots = [
      shot("a", { status: "failed" }), // its picture failed
      pictured("b", { status: "failed", clipSize: "draft" }), // its clip failed
      pictured("c", { status: "failed", clipSize: "full" }),
      shot("d", { status: "failed", startFrom: "text", clipSize: "draft" }), // needs no picture: its clip failed
      pictured("e", { status: "failed", locked: true }),
      shot("f"),
    ];
    expect(destinationOf("retry-failed", "pictures")).toEqual({ kind: "batch", batch: "failed-pictures", tab: "pictures" });
    expect(destinationOf("retry-failed", "clips")).toEqual({ kind: "batch", batch: "failed", tab: "clips" });
    expect(batchRuns("failed-pictures", project(shots), null)).toEqual([{ what: "still", shotIds: ["a"], force: false, draft: false }]);
    expect(batchRuns("failed", project(shots), null)).toEqual([
      { what: "clip", shotIds: ["b", "d"], force: false, draft: true },
      { what: "clip", shotIds: ["c"], force: false, draft: false },
    ]);
    expect(batchArgs("failed", project([shot("b")]), null)).toBeNull();
    expect(batchArgs("failed-pictures", project([shot("b")]), null)).toBeNull();
  });

  it("Make them again makes each changed shot at its own size, its picture first when that is behind too (ST-6)", () => {
    const redone = made("b", "final", { status: "stale", clipSize: "draft" }); // only its clip is behind its picture
    redone.takes[0] = { ...redone.takes[0], still: "s.png", clip: "c.mp4", hashes: { still: "new", clip: "c" }, settings: { clipStill: "old" } } as never;
    const shots = [
      made("a", "final", { status: "stale", clipSize: "draft" }),
      redone,
      made("c", "final", { status: "stale", clipSize: "full" }),
      made("d", "final", { status: "stale", clipSize: "draft", startFrom: "previous-shot" }),
    ];
    expect(batchRuns("stale", project(shots), null)).toEqual([
      { what: "still", shotIds: ["a"], force: false, draft: false },
      { what: "clip", shotIds: ["a", "b", "d"], force: false, draft: true },
      { what: "both", shotIds: ["c"], force: false, draft: false },
    ]);
  });
});

describe("which stages show", () => {
  it("hides Song and Lip sync for a film without a song", () => {
    const ids = visibleStages(filmStages("pictures").stages).map((s) => s.id);
    expect(ids).toEqual(["overview", "style", "cast", "shots", "pictures", "clips", "timeline", "export"]);
  });

  it("shows Song and Lip sync once a song is attached", () => {
    const block = filmStages("pictures", { song: { applies: true, status: "done" }, lipsync: { applies: true } });
    expect(visibleStages(block.stages)).toHaveLength(10);
  });

  it("shows Song and Lip sync for a music video start before the song is attached, and leads with Song", () => {
    const block = filmStages("pictures");
    expect(visibleStages(block.stages, { musicVideo: true }).map((s) => s.id)).toContain("song");
    expect(currentStage(block, { musicVideo: true })).toBe("song");
    expect(currentStage(block)).toBe("pictures");
    const attached = filmStages("pictures", { song: { applies: true, status: "done" } });
    expect(currentStage(attached, { musicVideo: true })).toBe("pictures");
  });
});

describe("Make the lip-sync clips (SF-10)", () => {
  const waiting = (...ids: string[]) => ({ coverage: { source: "stem", at: 1, counts: {} as never, shots: ids.map((shotId, i) => ({ shotId, number: i + 1, state: "waiting", fix: "make-lipsync" })) } as never });

  it("starts the clips of the shots that wait, at their own size, and opens Clips where they are followed", () => {
    expect(destinationOf("make-lipsync", "lipsync")).toEqual({ kind: "batch", batch: "lipsync", tab: "clips" });
    const still = (id: string, extra: Partial<StoryboardShot> = {}) => shot(id, { takes: [{ id: "t", still: "s.png", clip: null, hashes: {}, settings: {} }] as never, activeTake: "t", ...extra });
    const film = { shots: [still("a"), still("b", { status: "failed" }), shot("c"), still("d", { clipSize: "full" }), still("e", { locked: true }), still("f"), made("g", "draft", { status: "stale" })] };
    const guide = waiting("a", "b", "c", "d", "e", "g");
    expect(batchArgs("lipsync", film, guide)?.shotIds).toEqual(["a", "b", "c", "d", "g"]);
    expect(batchRuns("lipsync", film, guide)).toEqual([
      { what: "still", shotIds: ["c", "g"], force: false, draft: false },
      { what: "clip", shotIds: ["a", "b", "c", "g"], force: false, draft: true },
      { what: "both", shotIds: ["d"], force: false, draft: false },
    ]);
    expect(batchRuns("lipsync", film, waiting())).toEqual([]);
    expect(batchArgs("lipsync", film, null)).toBeNull();
  });

  it("leaves the shots whose vocal the clips model cannot follow out of every other run that makes clips", () => {
    const unsung = new Set(["a"]);
    const sung = { vocalClip: "v.wav" } as Partial<StoryboardShot>;
    const of = (status: string, extra = {}) => ({ shots: ["a", "b"].map((id) => made(id, "final", { ...sung, status, clipSize: "full", ...extra } as never)) });
    for (const [batch, film] of [["stale", of("stale")], ["failed", of("failed")], ["final", of("done", { kept: true, takes: made("x", "draft").takes })]] as const) {
      expect(batchArgs(batch, film, quality())?.shotIds, batch).toEqual(["a", "b"]);
      expect(batchArgs(batch, film, quality(), undefined, unsung)?.shotIds, batch).toEqual(["b"]);
      expect(new Set(batchRuns(batch, film, quality(), undefined, unsung).flatMap((run) => run.shotIds)), batch).toEqual(new Set(["b"]));
      expect(batchArgs(batch, film, quality(), undefined, new Set(["a", "b"])), batch).toBeNull();
    }
    const unmade = { shots: [shot("a", sung), shot("b")] };
    expect(batchRuns("missing", unmade, quality(), undefined, unsung).flatMap((run) => run.shotIds)).toEqual(["b", "b"]);  // its picture, its clip
    expect(batchArgs("pictures", unmade, quality(), undefined, unsung)?.shotIds).toEqual(["a", "b"]);  // a picture needs no model for clips
  });
});

describe("a music video by its shot list (ST-2)", () => {
  it("shows Song and Lip sync without leading with Song", () => {
    const block = filmStages("pictures");
    expect(visibleStages(block.stages, { songStage: true }).map((s) => s.id)).toEqual(expect.arrayContaining(["song", "lipsync"]));
    expect(currentStage(block, { songStage: true })).toBe("pictures");
  });

  it("is the pick on Overview, else what the backend reads from the brief, asked once per brief", async () => {
    const asked: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (String(url).endsWith("/api/storyboard/projects/p1/shot-templates")) asked.push(String(url));
      return new Response(JSON.stringify({ used: "music-video" }), { status: 200, headers: { "Content-Type": "application/json" } });
    }));
    const film = (plan: Record<string, unknown>, song: unknown = null) => ({ id: "p1", plan, song }) as unknown as StoryboardProject;
    let project: StoryboardProject | null = null;
    const hook = mountHook(() => useMusicVideoList(project));
    expect(hook.now).toBe(false);
    project = film({ template: "music-video", brief: "" });
    hook.rerender();
    expect(hook.now).toBe(true);
    project = film({ template: "none", brief: "A music video for my song" });
    hook.rerender();
    expect(hook.now).toBe(false);
    expect(asked).toEqual([]);
    project = film({ template: "auto", brief: "A music video for my song" });
    hook.rerender();
    await vi.waitFor(() => expect(hook.now).toBe(true));
    project = film({ template: "auto", brief: "A music video for my song" });
    hook.rerender();
    expect(asked).toHaveLength(1);
    hook.unmount();
    vi.unstubAllGlobals();
  });
});

describe("how each stage reads", () => {
  it("marks done, current, needs a look, under way, skipped and to do", () => {
    const block = filmStages("clips", {
      cast: { status: "done" },
      pictures: { status: "in-progress" },
      clips: { status: "needs-attention" },
      export: { status: "needs-attention" },
    });
    const looks = Object.fromEntries(railStages(block).map((r) => [r.stage.id, r.look]));
    expect(looks).toEqual({
      overview: "done",
      style: "skipped", // optional, never started, and the work moved past it
      cast: "done",
      shots: "done",
      pictures: "progress",
      clips: "attention", // current, and it needs a look
      timeline: "todo", // optional but still ahead
      export: "attention",
    });
    expect(railStages(block).filter((r) => r.current).map((r) => r.stage.id)).toEqual(["clips"]);
    expect(railStages(block).map((r) => r.number)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("marks nothing current when every stage is done, and shows the last stage", () => {
    const all = filmStages(null, Object.fromEntries(["style", "cast", "pictures", "clips", "timeline", "export"].map((id) => [id, { status: "done" }])));
    const rail = railStages(all);
    expect(rail.every((r) => r.look === "done")).toBe(true);
    expect(shownStage(rail, null)?.stage.id).toBe("export");
  });

  it("shows the picked stage, else the current one", () => {
    const rail = railStages(filmStages("pictures"));
    expect(shownStage(rail, null)?.stage.id).toBe("pictures");
    expect(shownStage(rail, "timeline")?.stage.id).toBe("timeline");
    expect(shownStage(rail, "song")?.stage.id).toBe("pictures"); // hidden: falls back to the current one
  });
});

describe("the Board's id", () => {
  it("stays `freestyle`, so remembered routes still open it", () => {
    expect(PROJECT_TABS).toContain("freestyle");
  });
});

describe("Music video start (audit change 9)", () => {
  function memoryStorage(): Storage {
    const data = new Map<string, string>();
    return {
      get length() {
        return data.size;
      },
      clear: () => data.clear(),
      getItem: (key) => data.get(key) ?? null,
      key: (index) => Array.from(data.keys())[index] ?? null,
      removeItem: (key) => void data.delete(key),
      setItem: (key, value) => void data.set(key, String(value)),
    };
  }
  beforeEach(() => vi.stubGlobal("window", Object.assign(new EventTarget(), { localStorage: memoryStorage() })));
  afterEach(() => vi.unstubAllGlobals());

  it("is a template with no shots of its own, offered right after Blank", () => {
    const music = templateById("musicVideo");
    expect(PROJECT_TEMPLATES[1].id).toBe("musicVideo");
    expect(music.musicVideo).toBe(true);
    expect(music.shots).toEqual([]);
  });

  it("remembers which projects started as a music video, and survives bad storage", () => {
    expect(isMusicVideo("p1")).toBe(false);
    markMusicVideo("p1");
    markMusicVideo("p1");
    expect(isMusicVideo("p1")).toBe(true);
    expect(isMusicVideo("p2")).toBe(false);
    expect(JSON.parse(window.localStorage.getItem(MUSIC_VIDEO_KEY) ?? "[]")).toEqual(["p1"]);
    window.localStorage.setItem(MUSIC_VIDEO_KEY, "{bad");
    expect(isMusicVideo("p1")).toBe(false);
    expect(isMusicVideo(null)).toBe(false);
  });
});

describe("the Song section (audit item: Add the song lands at the top of Plan)", () => {
  it("names the song actions whose work is in the Song section", () => {
    const song = ACTIONS.filter(opensSongSection);
    expect(song).toEqual(["attach-song", "cut-plan", "assign-vocals", "open-coverage"]);
    for (const action of song) expect(destinationOf(action)).toEqual({ kind: "tab", tab: "shots" });
  });

  it("focuses and scrolls to the Song heading once the Plan tab has drawn it", () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => frames.push(cb));
    vi.stubGlobal("cancelAnimationFrame", vi.fn());
    try {
      const heading = { focus: vi.fn(), scrollIntoView: vi.fn() };
      let drawn = false;
      const doc = { getElementById: (id: string) => (drawn && id === "song-panel-title" ? heading : null) } as unknown as Document;
      focusSongSection(doc);
      frames.shift()?.(0); // the tab has not rendered yet: it looks again
      expect(frames).toHaveLength(1);
      expect(heading.focus).not.toHaveBeenCalled();
      drawn = true;
      frames.shift()?.(0);
      expect(heading.focus).toHaveBeenCalled();
      expect(heading.scrollIntoView).toHaveBeenCalled();
      expect(frames).toHaveLength(0);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("the film's score on the Sound stage (review 2026-12-15, item 4)", () => {
  const t = (_key: string, options: Record<string, unknown>) =>
    String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name]));
  const base = { wanted: true, made: false, seconds: 64, caption: "", reason: null };

  it("says what it makes, or which music model is needed", () => {
    expect(scoreLine(t, { ...base, model: { id: "ace", name: "ACE-Step 1.5" }, needed: null }))
      .toBe("Makes 64 s of music from the brief with ACE-Step 1.5, on the music lane.");
    expect(scoreLine(t, { ...base, model: null, needed: { id: "ace", name: "ACE-Step 1.5", installed: false } }))
      .toBe("No music model can run here. The score needs ACE-Step 1.5: get it under Music and Audio > Models.");
    expect(scoreLine(t, { ...base, model: null, needed: null })).toContain("install one under Music and Audio > Models");
  });

  it("opens the Timeline when the button is not drawn in place", () => {
    expect(destinationOf("make-score")).toEqual({ kind: "tab", tab: "timeline" });
  });
});
