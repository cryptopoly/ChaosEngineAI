/** Takes, shots, runs and a project for the variations tests. */
import type { StoryboardBatchRecord, StoryboardBatchResult, StoryboardProject, StoryboardShot, StoryboardTake } from "../../../../types";

export const hash = (c: string) => c.repeat(64);

export function take(id: string, createdAt: number, still: string | null, clip: string | null, extra: Partial<StoryboardTake> = {}): StoryboardTake {
  return {
    id,
    still: still ? `media/${still}.png` : null,
    clip: clip ? `media/${clip}.mp4` : null,
    hashes: { still: still ? hash(still) : null, clip: clip ? hash(clip) : null },
    settings: {},
    measuredSeconds: 2,
    createdAt,
    origin: "batch",
    basis: "x",
    ...extra,
  } as StoryboardTake;
}

export function shot(takes: StoryboardTake[], extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id: "s1", order: 0, title: "", status: "done", stillPrompt: "A lighthouse", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes, activeTake: takes[0]?.id ?? null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  } as StoryboardShot;
}

export function batch(what: StoryboardBatchRecord["what"], results: Partial<StoryboardBatchResult>[], extra: Partial<StoryboardBatchRecord> = {}): StoryboardBatchRecord {
  return {
    id: "b1", what, force: false, state: "running", createdAt: 1, finishedAt: null,
    results: results.map((r) => ({ shotId: "s1", kind: what === "more-clips" ? "clip" : "still", state: "queued", takeId: null, error: null, ...r })),
    ...extra,
  } as StoryboardBatchRecord;
}

export function project(shots: StoryboardShot[], batches: StoryboardBatchRecord[] = [], id = "p"): StoryboardProject {
  return { id, revision: 1, defaults: { width: 1280, height: 720 }, shots, batches } as unknown as StoryboardProject;
}

/** Picture a has two clips (t1 in use, t3), picture b one clip (t2), picture c is on its own with no clip yet (t4). */
export function fourTakes(extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return shot([take("t1", 1, "a", "x"), take("t2", 2, "b", "y"), take("t3", 3, "a", "z"), take("t4", 4, "c", null)], { activeTake: "t1", ...extra });
}
