import { describe, expect, it } from "vitest";
import { StoryboardApiError, StoryboardRevisionConflict } from "../../../api/storyboard";
import type { StoryboardBatchRecord, StoryboardProject, StoryboardShot, StoryboardTake } from "../../../types";
import { shotSeconds } from "../planLogic";
import {
  batchProgress,
  classifyFailure,
  draftFromShot,
  drawerEscapeAction,
  emptyThumbState,
  hasNoPrompt,
  importKindOf,
  mapWithLimit,
  missingShotIds,
  shotPatchFromDraft,
  sortByRecent,
  thumbnailOf,
  toggleReference,
  trapTabTarget,
} from "../storyboardLogic";

function take(id: string, extra: Partial<StoryboardTake> = {}): StoryboardTake {
  return { id, still: null, clip: null, hashes: {}, settings: {}, measuredSeconds: null, createdAt: 0, origin: "upload", basis: null, ...extra };
}

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "a lighthouse", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function batch(results: StoryboardBatchRecord["results"], state: StoryboardBatchRecord["state"] = "running"): StoryboardBatchRecord {
  return { id: "b_1", what: "both", force: false, state, createdAt: 0, finishedAt: null, results };
}

describe("shot card state", () => {
  it("shows the still of the active take, else its clip", () => {
    const both = shot("a", { takes: [take("t1", { still: "media/a/t1/still.png", clip: "media/a/t1/clip.mp4" })], activeTake: "t1" });
    const clipOnly = shot("b", { takes: [take("t1", { clip: "media/b/t1/clip.mp4" })], activeTake: "t1" });
    expect(thumbnailOf(both)).toEqual({ kind: "still", path: "media/a/t1/still.png" });
    expect(thumbnailOf(clipOnly)).toEqual({ kind: "clip", path: "media/b/t1/clip.mp4" });
    expect(thumbnailOf(shot("c"))).toBeNull();
  });
});

describe("batch progress", () => {
  const r = (shotId: string, kind: "still" | "clip", state: StoryboardBatchRecord["results"][number]["state"]) =>
    ({ shotId, kind, state, takeId: null, error: null });

  it("counts stills first, with the shot being made", () => {
    const progress = batchProgress(
      batch([
        r("a", "still", "done"), r("b", "still", "running"), r("c", "still", "queued"),
        r("a", "clip", "queued"), r("b", "clip", "queued"), r("c", "clip", "queued"),
      ]),
    );
    expect(progress).toEqual({ kind: "stills", done: 1, total: 3, shotNumber: 2, shotCount: 3, thenClips: true });
  });

  it("moves on to clips once every still is finished", () => {
    const progress = batchProgress(
      batch([
        r("a", "still", "done"), r("b", "still", "failed"),
        r("a", "clip", "done"), r("b", "clip", "running"),
      ]),
    );
    expect(progress).toMatchObject({ kind: "clips", done: 1, total: 2, shotNumber: 2 });
  });

  it("returns null for an empty batch", () => {
    expect(batchProgress(batch([]))).toBeNull();
  });
});

describe("which shots a batch makes", () => {
  const withTake = (id: string, extra: Partial<StoryboardShot> = {}) =>
    shot(id, { takes: [take("t1", { clip: `media/${id}/t1/clip.mp4` })], activeTake: "t1", status: "done", ...extra });

  it("makes missing: unlocked shots without an active take that a batch can make", () => {
    const shots = [
      shot("a"),
      withTake("b"),
      shot("c", { locked: true }),
      shot("d", { startFrom: "upload" }),
      shot("e", { status: "missing" }),
    ];
    expect(missingShotIds(shots)).toEqual(["a"]);
    // A still without a clip is missing its clip.
    const still = shot("f", { takes: [take("t1", { still: "media/f/t1/still.png" })], activeTake: "t1", status: "done" });
    expect(missingShotIds([...shots, still])).toEqual(["a", "f"]);
  });

  it("leaves shots with no prompt out of Make (review 2026-12-15)", () => {
    const blank = shot("g", { stillPrompt: "" });
    // A still imported into an empty shot: its clip has nothing to be made from.
    const imported = shot("h", { stillPrompt: "", takes: [take("t1", { still: "media/h/t1/still.png" })], activeTake: "t1", status: "done" });
    const motionOnly = shot("i", { stillPrompt: "", motionPrompt: "she turns" });
    const fromPrevious = shot("j", { stillPrompt: "", motionPrompt: "she turns", startFrom: "previous-shot" });
    const titled = shot("k", { stillPrompt: "", title: "The bridge" });
    for (const s of [blank, imported, motionOnly]) expect(hasNoPrompt(s)).toBe(true);
    for (const s of [fromPrevious, titled, shot("l")]) expect(hasNoPrompt(s)).toBe(false);
    const shots = [shot("a"), blank, imported, motionOnly, fromPrevious, titled];
    expect(missingShotIds(shots)).toEqual(["a", "j", "k"]);
  });
});

describe("shot editor draft", () => {
  it("sends only what changed", () => {
    const s = shot("a", { stillPrompt: "a lighthouse", seconds: 4, seed: 12 });
    const draft = { ...draftFromShot(s), stillPrompt: "a lighthouse at dusk", seed: "" };
    expect(shotPatchFromDraft(s, draft)).toEqual({ stillPrompt: "a lighthouse at dusk", seed: null });
    expect(shotPatchFromDraft(s, draftFromShot(s))).toEqual({});
  });

  it("shows a length to one decimal and does not call an untouched length a change", () => {
    const s = shot("a", { seconds: 4.453 });
    expect(draftFromShot(s).seconds).toBe("4.5");
    expect(shotPatchFromDraft(s, draftFromShot(s))).toEqual({});
    expect(shotPatchFromDraft(s, { ...draftFromShot(s), seconds: "6" })).toEqual({ seconds: 6 });
    expect(shotSeconds(4)).toBe("4.0");
    expect(shotSeconds(3.431)).toBe("3.4");
    expect(shotSeconds(3.38)).toBe("3.4");
    expect(shotSeconds(Number.NaN)).toBe("0.0");
  });

  it("reads numbers and clears an empty trim-out", () => {
    const s = shot("a", { trimOut: 3 });
    const draft = { ...draftFromShot(s), seconds: "6.5", trimOut: "", speed: "2" };
    expect(shotPatchFromDraft(s, draft)).toEqual({ seconds: 6.5, trimOut: null, speed: 2 });
  });

  it("toggles references and keeps the limit of eight", () => {
    expect(toggleReference(["r1"], "r2")).toEqual(["r1", "r2"]);
    expect(toggleReference(["r1", "r2"], "r1")).toEqual(["r2"]);
    const full = ["1", "2", "3", "4", "5", "6", "7", "8"];
    expect(toggleReference(full, "9")).toBe(full);
  });

  it("picks the import argument from the file extension", () => {
    expect(importKindOf("/x/a.PNG")).toBe("still");
    expect(importKindOf("/x/a.mp4")).toBe("clip");
    expect(importKindOf("/x/a.txt")).toBeNull();
  });
});

describe("failed requests", () => {
  it("adopts the fresh project on a revision conflict", () => {
    const project = { id: "abc", revision: 9 } as unknown as StoryboardProject;
    expect(classifyFailure(new StoryboardRevisionConflict("stale", project))).toEqual({ kind: "conflict", project });
  });

  it("reports anything else as an error message", () => {
    expect(classifyFailure(new StoryboardApiError("Unknown shot", 400))).toEqual({ kind: "error", message: "Unknown shot" });
    expect(classifyFailure("boom")).toEqual({ kind: "error", message: "boom" });
  });
});

describe("project ordering", () => {
  it("sorts the most recently changed first", () => {
    expect(sortByRecent([{ recency: 1, n: "a" }, { recency: 9, n: "b" }, { recency: 5, n: "c" }]).map((x) => x.n)).toEqual(["b", "c", "a"]);
  });
});

describe("shot editor keys", () => {
  it("Escape asks before it throws away edits and does nothing mid-composition", () => {
    const base = { key: "Escape", isComposing: false, dirty: false, confirming: false };
    expect(drawerEscapeAction(base)).toBe("close");
    expect(drawerEscapeAction({ ...base, dirty: true })).toBe("ask");
    expect(drawerEscapeAction({ ...base, dirty: true, isComposing: true })).toBe("none");
    expect(drawerEscapeAction({ ...base, dirty: true, confirming: true })).toBe("none");
    expect(drawerEscapeAction({ ...base, key: "a" })).toBe("none");
  });

  it("keeps Tab inside the drawer", () => {
    expect(trapTabTarget(5, 4, false)).toBe(0);
    expect(trapTabTarget(5, 0, true)).toBe(4);
    expect(trapTabTarget(5, 2, false)).toBeNull();
    expect(trapTabTarget(5, -1, false)).toBe(0);
    expect(trapTabTarget(5, -1, true)).toBe(4);
    expect(trapTabTarget(0, -1, false)).toBeNull();
  });
});

describe("mapWithLimit", () => {
  it("never runs more than the limit at once and keeps the order", async () => {
    let running = 0;
    let peak = 0;
    const out = await mapWithLimit([1, 2, 3, 4, 5, 6, 7], 3, async (n) => {
      running += 1;
      peak = Math.max(peak, running);
      await new Promise((resolve) => setTimeout(resolve, 2));
      running -= 1;
      return n * 10;
    });
    expect(out).toEqual([10, 20, 30, 40, 50, 60, 70]);
    expect(peak).toBe(3);
    expect(await mapWithLimit([], 3, async (n) => n)).toEqual([]);
  });
});

describe("emptyThumbState", () => {
  it("tells no shots, shots without takes, and shots with takes apart", () => {
    expect(emptyThumbState({ shots: [] })).toBe("noShots");
    expect(emptyThumbState({ shots: [shot("a"), shot("b")] })).toBe("noTakes");
    expect(emptyThumbState({ shots: [shot("a"), shot("b", { takes: [take("t")] })] })).toBe("noPreview");
  });
});
