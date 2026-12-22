/** The Pictures and Clips steps' pure rules (WP5): pictures and clips of a shot, sizes, references, runs and times. */
import { describe, expect, it } from "vitest";
import type { StoryboardProject, StoryboardQuality } from "../../../../../types";
import { batch, fourTakes, shot, take } from "../../../variations/__tests__/fixtures";
import {
  allSize,
  bySize,
  canMakeClip,
  clipChoices,
  hasPictureInFilm,
  madeCounts,
  makingSlots,
  missingClipIds,
  missingPictureIds,
  perPicture,
  perShotClip,
  pictureChoices,
  shotReferences,
  smallClipIds,
  sumTimes,
  timesN,
} from "../makingLogic";

const quality = {
  target: { width: 1280, height: 720 },
  draftSize: { width: 640, height: 360 },
  draftClipSize: { width: 640, height: 360 },
  takes: {},
} as unknown as StoryboardQuality;

describe("pictures of a shot", () => {
  it("numbers each picture once, oldest first, marks the one in the film and the take a pick puts in", () => {
    const choices = pictureChoices(fourTakes({ activeTake: "t2" }), quality);
    expect(choices.map((c) => [c.number, c.picked, c.clips])).toEqual([[1, false, 2], [2, true, 1], [3, false, 0]]);
    // Picture 1 has two clips and no still-only take: picking it puts its newest clip in.
    expect(choices[0].pickTake).toBe("t3");
    expect(choices[2].pickTake).toBe("t4");
    expect(choices[1].pickTake).toBe("t2");
  });

  it("marks an older project's small picture as a draft, by its recorded size, else its pass", () => {
    const old = shot([take("d", 1, "a", null, { renderPass: "draft" }), take("f", 2, "b", null)]);
    expect(pictureChoices(old, { ...quality, takes: {} }).map((c) => c.draft)).toEqual([true, false]);
    const sized = { ...quality, takes: { s1: { d: { still: { width: 1280, height: 720 } } } } } as unknown as StoryboardQuality;
    expect(pictureChoices(old, sized)[0].draft).toBe(false);
  });

  it("Make every missing picture skips text starts, locked shots, shots with no words and shots with a picture", () => {
    const shots = [
      shot([], { id: "a" }),
      shot([], { id: "b", locked: true }),
      shot([], { id: "c", stillPrompt: " ", motionPrompt: "" }),
      shot([], { id: "d", startFrom: "text" }),
      shot([take("t", 1, "p", null)], { id: "e" }),
      shot([], { id: "f", startFrom: "upload" }),
    ];
    expect(missingPictureIds(shots)).toEqual(["a"]);
  });
});

describe("what goes when every shot is written again (ST-8)", () => {
  it("counts each picture once and every clip, over all the shots", () => {
    expect(madeCounts([fourTakes(), shot([take("t9", 1, "q", null)], { id: "b" }), shot([], { id: "c" })])).toEqual({ pictures: 4, clips: 3 });
    expect(madeCounts([shot([])])).toEqual({ pictures: 0, clips: 0 });
  });
});

describe("clips of a shot", () => {
  it("names the picture each clip came from and its size", () => {
    const s = fourTakes({ activeTake: "t3" });
    const labelled = { ...quality, takes: { s1: { t1: { clipSize: "full" }, t2: { clipSize: "draft" } } } } as unknown as StoryboardQuality;
    const clips = clipChoices(s, labelled);
    expect(clips.map((c) => [c.take.id, c.number, c.picture, c.picked, c.fromPicked, c.size])).toEqual([
      ["t1", 1, 1, false, true, "full"],
      ["t2", 2, 2, false, false, "draft"],
      ["t3", 3, 1, true, true, "full"],
    ]);
  });

  it("can make a clip from a picked picture, from text or the shot before; never for uploads, lost or locked shots", () => {
    expect(canMakeClip(shot([take("t", 1, "p", null)], { activeTake: "t" }))).toBe(true);
    expect(canMakeClip(shot([]))).toBe(false);
    expect(canMakeClip(shot([], { startFrom: "text" }))).toBe(true);
    expect(canMakeClip(shot([], { startFrom: "previous-shot" }))).toBe(true);
    expect(canMakeClip(shot([], { startFrom: "upload" }))).toBe(false);
    expect(canMakeClip(shot([], { startFrom: "text", locked: true }))).toBe(false);
    expect(canMakeClip(shot([], { startFrom: "text", status: "missing" }))).toBe(false);
  });

  it("splits the missing clips by each shot's size, and reads the size for every shot", () => {
    const shots = [
      shot([take("t", 1, "p", null)], { id: "a", activeTake: "t", clipSize: "full" }),
      shot([], { id: "b", startFrom: "text" }),
      shot([take("u", 1, "p", "c")], { id: "c", activeTake: "u", clipSize: "full" }),
    ];
    const missing = missingClipIds(shots);
    expect(missing).toEqual(["a", "b"]);
    expect(bySize(shots, missing)).toEqual({ draft: ["b"], full: ["a"] });
    expect(allSize(shots)).toBeNull();
    expect(allSize([shots[0], shots[2]])).toBe("full");
    expect(allSize([])).toBeNull();
  });

  it("names the shots set to Full size with a draft in the film: the backend's list first", () => {
    const shots = [
      shot([take("u", 1, "p", "c", { renderPass: "draft" })], { id: "a", activeTake: "u", clipSize: "full" }),
      shot([take("v", 1, "p", "c", { renderPass: "draft" })], { id: "b", activeTake: "v" }),
    ];
    expect(smallClipIds(shots, quality)).toEqual(["a"]);
    expect(smallClipIds(shots, { ...quality, smallClips: [] })).toEqual([]);
  });
});

describe("references a picture uses", () => {
  const ref = (id: string, name: string, extra: Record<string, unknown> = {}) => ({
    id, name, description: "", images: [{ path: `refs/${id}.png`, hash: "h" }], inEveryShot: false, ...extra,
  });
  const film = {
    references: {
      styles: [ref("st", "Look"), { ...ref("empty", ""), images: [] }],
      characters: [ref("c1", "Ada"), ref("c2", "Bo", { inEveryShot: true }), { ...ref("c3", "Cy", { inEveryShot: true }), images: [] }],
      places: [ref("p1", "Harbour")],
    },
  } as unknown as StoryboardProject;

  it("lists the style, the ticked cast and places, then everyone in every shot not left out", () => {
    const chips = shotReferences(film, { referenceImages: ["p1", "c1", "gone"], castOut: ["c3"] });
    expect(chips.map((c) => [c.kind, c.id, Boolean(c.image)])).toEqual([
      ["style", "st", true], ["place", "p1", true], ["character", "c1", true], ["character", "c2", true],
    ]);
    const withC3 = shotReferences(film, { referenceImages: [] });
    expect(withC3.find((c) => c.id === "c3")?.image).toBeNull();
  });

  it("leaves the style out when the film says not to use it", () => {
    const off = { ...film, brand: { styleUse: "off" } } as unknown as StoryboardProject;
    expect(shotReferences(off, { referenceImages: [] }).some((c) => c.kind === "style")).toBe(false);
  });
});

describe("runs on their way and times", () => {
  it("shows each queued or running step of this shot and kind, numbered within a variations run", () => {
    const run = batch("more-stills", [{ state: "done", variation: 1 }, { state: "running", variation: 2 }, { state: "queued", variation: 3 }, { state: "queued", shotId: "other", variation: 1 }]);
    const slots = makingSlots([run, null], { id: "s1" }, "still");
    expect(slots.map((s) => [s.state, s.variation])).toEqual([["running", { n: 2, total: 3 }], ["queued", { n: 3, total: 3 }]]);
    expect(makingSlots([{ ...run, state: "done" }], { id: "s1" }, "still")).toEqual([]);
    expect(makingSlots([run], { id: "s1" }, "clip")).toEqual([]);
  });

  it("prices one picture, shares a clip run by length, and adds up only known times", () => {
    expect(perPicture({ seconds: 120, stills: 4, basis: "measured" })).toEqual({ seconds: 30, measured: true });
    expect(perPicture({ seconds: null, stills: 4, basis: "estimated" } as never)).toBeNull();
    const shares = perShotClip({ seconds: 90, basis: "estimated" }, [{ id: "a", seconds: 2 }, { id: "b", seconds: 4 }]);
    expect(shares.get("a")).toEqual({ seconds: 30, measured: false });
    expect(shares.get("b")?.seconds).toBe(60);
    expect(sumTimes([shares.get("a"), { seconds: 5, measured: true }])).toEqual({ seconds: 35, measured: false });
    expect(sumTimes([shares.get("a"), null])).toBeNull();
    expect(sumTimes([])).toBeNull();
    expect(timesN({ seconds: 10, measured: true }, 4)).toEqual({ seconds: 40, measured: true });
  });
});

describe("a shot's picture in the film (B1525 fix D)", () => {
  it("counts a still or the owner's own clip, never a clip made here from words alone", () => {
    expect(hasPictureInFilm(shot([take("t1", 1, "a", "c")]))).toBe(true);
    expect(hasPictureInFilm(shot([take("t1", 1, null, "c")]))).toBe(false);
    expect(hasPictureInFilm(shot([take("t1", 1, null, "c", { origin: "upload" })]))).toBe(true);
    expect(hasPictureInFilm(shot([take("t1", 1, null, "c")], { startFrom: "text" }))).toBe(true);
  });
});
