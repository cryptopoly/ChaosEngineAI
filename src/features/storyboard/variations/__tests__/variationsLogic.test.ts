import { describe, expect, it } from "vitest";
import i18n from "i18next";
import type { StoryboardTakeQuality } from "../../../../types";
import type { TFn } from "../../qualityText";
import {
  canMoreClips,
  canMoreStills,
  clipBehind,
  defaultCount,
  defaultDraft,
  isDraftSized,
  takeNames,
  takePlaces,
  takeShortName,
  variationStepName,
  liveVariations,
  liveVariationText,
  newTakeIds,
  otherTakeIds,
  placeholderRowKey,
  startArgs,
  takeGroups,
  takeLimitText,
  variationMemoryText,
  variationPlaceholders,
  variationRequest,
  variationRows,
  variationShotIds,
  variationTimeText,
} from "../variationsLogic";
import { batch, hash, shot, take } from "./fixtures";

const t = i18n.getFixedT("en", "studio") as unknown as TFn;
// Picture a has two clips (t1 in use, t3), picture b has one clip, picture c is on its own with no clip yet.
const t1 = take("t1", 1, "a", "x");
const t2 = take("t2", 2, "b", "y");
const t3 = take("t3", 3, "a", "z");
const t4 = take("t4", 4, "c", null);
const four = shot([t1, t2, t3, t4], { activeTake: "t1" });

describe("grouping a shot's takes by picture", () => {
  it("puts every clip under the picture it was made from, oldest picture first", () => {
    const groups = takeGroups(four);
    expect(groups.map((g) => g.picture.id)).toEqual(["t1", "t2", "t4"]);
    expect(groups[0].clips.map((c) => c.id)).toEqual(["t1", "t3"]);
    expect(groups[1].clips.map((c) => c.id)).toEqual(["t2"]);
    expect(groups[2].clips).toEqual([]);
    expect(groups[2].stillOnly?.map((c) => c.id)).toEqual(["t4"]);
  });

  it("keeps clips with no picture together in a row of their own", () => {
    const text = shot([take("t1", 1, null, "x"), take("t2", 2, null, "y")], { startFrom: "text" });
    const groups = takeGroups(text);
    expect(groups).toHaveLength(1);
    expect(groups[0].noPicture).toBe(true);
    expect(groups[0].clips.map((c) => c.id)).toEqual(["t1", "t2"]);
  });

  it("numbers the rows, marks the picture and the clip the film uses, and offers Use and Discard on the others only", () => {
    const rows = variationRows(four, new Set(["t3"]));
    expect(rows.map((r) => r.number)).toEqual([1, 2, 3]);
    const [a, b, c] = rows;
    expect(a.picture).toMatchObject({ inFilm: true, own: false, canUse: false, canDiscard: false });
    expect(a.clips[0]).toMatchObject({ inFilm: true, canUse: false, canDiscard: false, isNew: false });
    expect(a.clips[1]).toMatchObject({ inFilm: false, canUse: true, canDiscard: true, isNew: true });
    expect(b.picture?.inFilm).toBe(false);
    // A picture with no clip is its own take: it can be used (the film then leaves the shot out until its clip).
    expect(c.picture).toMatchObject({ own: true, canUse: true, canDiscard: true });
    expect(rows.every((r) => r.canMoreClips)).toBe(true);
  });

  it("says the film leaves the shot out when the take in use is a picture with no clip", () => {
    const rows = variationRows(shot([t1, t4], { activeTake: "t4" }), new Set());
    expect(rows[1].stillOnlyInFilm).toBe(true);
    expect(rows[1].picture).toMatchObject({ inFilm: true, canUse: false, canDiscard: false });
    expect(rows[0].stillOnlyInFilm).toBe(false);
  });

  it("marks a clip made from the old picture after Redo still as behind", () => {
    const redone = take("t9", 9, "n", "x", { settings: { clipStill: hash("o") } });
    expect(clipBehind(redone)).toBe(true);
    expect(clipBehind(take("t8", 8, "n", "x", { settings: { clipStill: hash("n") } }))).toBe(false);
    expect(variationRows(shot([redone]), new Set())[0].clips[0].behind).toBe(true);
  });

  it("lists every take but the one in use for Discard the others", () => {
    expect(otherTakeIds(four)).toEqual(["t2", "t3", "t4"]);
    expect(otherTakeIds(shot([t1], { activeTake: null }))).toEqual([]);
  });
});

describe("what a shot can make more of", () => {
  it("makes more pictures only when it makes its own still", () => {
    expect(canMoreStills(four)).toBe(true);
    expect(canMoreStills(shot([], { startFrom: "text" }))).toBe(false);
    expect(canMoreStills(shot([], { startFrom: "upload" }))).toBe(false);
  });

  it("makes more clips from a picture, or with no picture for a text or continued shot, never for an upload", () => {
    expect(canMoreClips(four)).toBe(true);
    expect(canMoreClips(shot([]))).toBe(false);
    expect(canMoreClips(shot([], { startFrom: "text" }))).toBe(true);
    expect(canMoreClips(shot([t1], { startFrom: "upload" }))).toBe(false);
  });

  it("asks four pictures or two clips by default", () => {
    expect(defaultCount("more-stills")).toBe(4);
    expect(defaultCount("more-clips")).toBe(2);
  });

  it("says when more would pass the 50-take limit", () => {
    expect(takeLimitText(t, 3, 46, 4)).toBeNull();
    expect(takeLimitText(t, 3, 48, 4)).toBe("Shot 3 has 48 takes. A shot holds 50. Discard some first.");
  });

  it("covers the unlocked shots a request for several works on", () => {
    const locked = { ...four, id: "s2", locked: true };
    const empty = shot([], { id: "s3" });
    const text = shot([], { id: "s4", startFrom: "text" });
    const shots = [four, locked, empty, text];
    expect(variationShotIds(shots, "more-stills", [])).toEqual(["s1", "s3"]);
    expect(variationShotIds(shots, "more-clips", [])).toEqual(["s1", "s4"]);
    expect(variationShotIds(shots, "more-clips", ["s1", "s2"])).toEqual(["s1"]);
  });
});

describe("the size a variation is made at", () => {
  const target = { width: 1280, height: 720 };
  const sized = (still: [number, number] | null, clip: [number, number] | null, pass: "draft" | "final" = "final"): StoryboardTakeQuality => ({
    pass, draft: pass === "draft",
    still: still ? { width: still[0], height: still[1] } : null,
    clip: clip ? { width: clip[0], height: clip[1] } : null,
    stillStale: false, clipStale: false,
  });

  const draftSize = { width: 640, height: 384 };

  it("follows the size the varied take was really made at, not only its pass", () => {
    // Marked final, but its clip came out at the draft size after the full size failed.
    const quality = { t1: sized([1280, 720], [640, 360], "final") };
    expect(defaultDraft(four, "more-clips", { takeId: "t1", target, draftSize, quality })).toBe(true);
    expect(defaultDraft(four, "more-stills", { target, draftSize, quality })).toBe(false);
  });

  it("calls a size a draft by the backend's rule: up to halfway between the draft and the full area", () => {
    // 960 x 600 is 576,000 pixels: over 0.6 of the full 921,600, but under halfway (583,680) from the draft's 245,760.
    expect(isDraftSized({ width: 960, height: 600 }, target, draftSize)).toBe(true);
    expect(isDraftSized({ width: 1024, height: 576 }, target, draftSize)).toBe(false);
    expect(isDraftSized({ width: 640, height: 384 }, target, draftSize)).toBe(true);
    // No draft size known, or drafts no smaller than the film: the size says nothing (the pass decides).
    expect(isDraftSized({ width: 640, height: 384 }, target, null)).toBeNull();
    expect(isDraftSized({ width: 640, height: 384 }, target, target)).toBeNull();
  });

  it("falls back to the pass when no size was recorded, and to a draft with no take", () => {
    expect(defaultDraft(shot([take("d", 1, "a", "x", { renderPass: "draft" })]), "more-stills", { target })).toBe(true);
    expect(defaultDraft(shot([take("f", 1, "a", "x", { renderPass: "final" })]), "more-stills", { target })).toBe(false);
    expect(defaultDraft(shot([]), "more-stills", { target })).toBe(true);
  });
});

describe("the request, its time and its memory", () => {
  it("sends Start the same fields the estimate was asked with", () => {
    const request = variationRequest("more-clips", ["s1"], 2, true, "t3");
    expect(request).toEqual({ what: "more-clips", shotIds: ["s1"], count: 2, draft: true, takeId: "t3" });
    expect(startArgs(request)).toEqual(["more-clips", ["s1"], false, true, { count: 2, takeId: "t3" }]);
    expect(startArgs(variationRequest("more-stills", ["s1"], 4, null))).toEqual(["more-stills", ["s1"], false, null, { count: 4 }]);
  });

  it("says the time for the count asked and that each adds the same again", () => {
    expect(variationTimeText(t, { seconds: 360 }, 4)).toBe("About 6 min for 4. Each variation adds the same time again.");
    expect(variationTimeText(t, { seconds: null }, 4)).toBe("The time is not known until one is made. Each variation adds the same time again.");
    expect(variationTimeText(t, null, 2)).toContain("not known");
  });

  it("names the memory it needs and when it may not fit", () => {
    expect(variationMemoryText(t, { peakGb: null })).toBeNull();
    expect(variationMemoryText(t, { peakGb: 21, room: "fits" })).toMatch(/^Needs about 21(\.0)? GB while it runs\.$/);
    expect(variationMemoryText(t, { peakGb: 21, room: "short" })).toContain("may not fit in the free memory now");
    expect(variationMemoryText(t, { peakGb: 21, room: "chat-unloads" })).toContain("chat model is unloaded");
  });
});

describe("the name of a take", () => {
  it("is the panel's: the picture, and the clip made from it, oldest first", () => {
    const name = takeNames(t, four);
    expect(["t1", "t3", "t2", "t4"].map(name)).toEqual(["Picture 1, clip 1", "Picture 1, clip 2", "Picture 2, clip 1", "Picture 3"]);
    const places = takePlaces(four);
    expect(["t1", "t3", "t2", "t4"].map((id) => takeShortName(t, places.get(id)!))).toEqual(["1·1", "1·2", "2·1", "3"]);
  });

  it("names a second copy of a picture with no clip, clips with no picture, and a take it cannot place", () => {
    const copies = shot([take("a1", 1, "a", null), take("a2", 2, "a", null)]);
    expect(["a1", "a2"].map(takeNames(t, copies))).toEqual(["Picture 1", "Picture 1, copy 2"]);
    const text = shot([take("c1", 1, null, "x"), take("c2", 2, null, "y")], { startFrom: "text" });
    expect(["c1", "c2"].map(takeNames(t, text))).toEqual(["Clip 1", "Clip 2"]);
    expect(takeShortName(t, takePlaces(text).get("c2")!)).toBe("2");
    expect(takeNames(t, shot([take("e", 1, null, null)]))("e")).toBe("Take 1");
  });
});

describe("a running variations run", () => {
  it("shows its steps with no take yet as placeholders, numbered by variation", () => {
    const run = batch("more-stills", [
      { state: "done", takeId: "t4", variation: 1 },
      { state: "running", variation: 2 },
      { state: "queued", variation: 3 },
      { state: "failed", variation: 4, code: "out-of-memory" },
      { shotId: "s2", state: "queued", variation: 1 },
    ]);
    const places = variationPlaceholders(run, four);
    expect(places.map((p) => [p.variation, p.state])).toEqual([[2, "running"], [3, "queued"], [4, "failed"]]);
    // Counted within the run, as the run bar and the card count it: "Picture 2 of 4".
    expect(places.map((p) => variationStepName(t, p.kind, p.variation, p.total))).toEqual(["Picture 2 of 4", "Picture 3 of 4", "Picture 4 of 4"]);
    expect(variationPlaceholders(batch("still", [{ state: "queued" }]), four)).toEqual([]);
  });

  it("puts clip placeholders in the row of the picture they are made from", () => {
    const run = batch("more-clips", [{ state: "running", variation: 1 }]);
    expect(placeholderRowKey(four, run, "t2")).toBe(hash("b"));
    expect(placeholderRowKey(four, run, null)).toBe(hash("a"));
    const landed = batch("more-clips", [{ state: "done", takeId: "t3" }, { state: "queued" }]);
    expect(placeholderRowKey(four, landed, "t2")).toBe(hash("a"));
    expect(placeholderRowKey(four, batch("more-stills", []), null)).toBeNull();
    // The backend names the take each step starts from: that wins over what this session remembers.
    const named = batch("more-clips", [{ state: "queued", fromTake: "t2" } as never]);
    expect(placeholderRowKey(four, named, "t1")).toBe(hash("b"));
  });

  it("tells each card which variation is being made and how many wait", () => {
    const run = batch("more-stills", [
      { state: "done", takeId: "t4", variation: 1 },
      { state: "running", variation: 2 },
      { state: "queued", variation: 3 },
      { shotId: "s2", state: "queued", variation: 1 },
      { shotId: "s2", state: "queued", variation: 2 },
    ]);
    const live = liveVariations(run);
    expect(live.get("s1")).toEqual({ kind: "still", making: 2, total: 3, waiting: 1 });
    expect(liveVariationText(t, live.get("s1"))).toBe("Picture 2 of 3 is being made");
    expect(liveVariationText(t, live.get("s2"))).toBe("2 variations wait their turn");
    expect(liveVariationText(t, { kind: "clip", making: null, total: 1, waiting: 1 })).toBe("1 variation waits its turn");
    expect(liveVariationText(t, { kind: "clip", making: 1, total: 2, waiting: 1 })).toBe("Clip 1 of 2 is being made");
    expect(liveVariations({ ...run, state: "done" }).size).toBe(0);
    expect(liveVariations(batch("still", [{ state: "running" }])).size).toBe(0);
  });

  it("marks as New what the newest run made for the shot, until it is looked at or used", () => {
    const project = { batches: [batch("more-clips", [{ state: "done", takeId: "t3" }, { state: "done", takeId: "t1" }], { state: "done" })] };
    expect([...newTakeIds(project, four, new Set())]).toEqual(["t3"]);
    expect([...newTakeIds(project, four, new Set(["t3"]))]).toEqual([]);
    expect([...newTakeIds({ batches: [] }, four, new Set())]).toEqual([]);
  });
});
