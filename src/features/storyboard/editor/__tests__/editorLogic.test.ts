import { describe, expect, it } from "vitest";
import type { StoryboardShotSpan } from "../../../../types";
import type { RoughCut } from "../../preview/roughCutLogic";
import { groupVariants } from "../../projectShellLogic";
import { shownTab } from "../../projectRoute";
import {
  copiesPending,
  dbToPercent,
  formatClock,
  mediaKindOf,
  moveId,
  nextVariantName,
  percentToDb,
  sameOrder,
  settleNumber,
  shotAt,
  sortFiles,
  splitPoint,
  trimRange,
  withPreviewCopies,
} from "../editorLogic";

function span(id: string, start: number, end: number, sourceIn = 0): StoryboardShotSpan {
  return {
    id, start, end, duration: end - start, source_in: sourceIn, source_out: sourceIn + (end - start),
    transition_type: "cut", transition_seconds: 0, measured: true, ready: true,
  };
}

describe("where a clip may start and end (VID-14)", () => {
  it("the start stays before the end and the end after the start", () => {
    expect(trimRange(1, 3, 4)).toEqual({ startMax: 2.9, endMin: 1.1 });
    expect(trimRange(0, null, 4)).toEqual({ startMax: 3.9, endMin: 0.1 });
    expect(trimRange(3, 9, 4)).toEqual({ startMax: 3.9, endMin: 3.1 }); // the clip's own end counts
    expect(trimRange(0.3, 0.6, 4)).toEqual({ startMax: 0.5, endMin: 0.4 }); // 0.3 + 0.1 and 0.6 - 0.1 in floating point
  });

  it("a clip shorter than the shortest part has no room at all, never a negative one", () => {
    expect(trimRange(0, null, 0.05)).toEqual({ startMax: 0, endMin: 0.05 });
  });

  it("a number typed outside moves to the nearest one possible and says so", () => {
    expect(settleNumber("5", 1, 0, 2.9)).toEqual({ value: 2.9, moved: true });
    expect(settleNumber("0.5", 3, 1.1, 4)).toEqual({ value: 1.1, moved: true });
    expect(settleNumber("2", 1, 0, 2.9)).toEqual({ value: 2, moved: false });
    expect(settleNumber("", 1, 0, 2.9)).toEqual({ value: 1, moved: false });
    expect(settleNumber("1.0", 1, 0, 2.9)).toEqual({ value: 1, moved: false });
  });
});

describe("files the Editor takes", () => {
  it("reads the kind from the extension, any case", () => {
    expect(mediaKindOf("IMG_0001.MOV")).toBe("video");
    expect(mediaKindOf("holiday.mkv")).toBe("video");
    expect(mediaKindOf("photo.JPeG")).toBe("image");
    expect(mediaKindOf("song.mp3")).toBe("audio");
    expect(mediaKindOf("notes.txt")).toBeNull();
    expect(mediaKindOf("no-extension")).toBeNull();
  });

  it("sorts usable files from the rest, keeping the order", () => {
    const { usable, refused } = sortFiles([{ name: "b.mp4" }, { name: "x.pdf" }, { name: "a.png" }, { name: "c.wav" }]);
    expect(usable.map((f) => f.name)).toEqual(["b.mp4", "a.png", "c.wav"]);
    expect(refused.map((f) => f.name)).toEqual(["x.pdf"]);
  });
});

describe("reordering", () => {
  it("moves an item to a new place", () => {
    expect(moveId(["a", "b", "c", "d"], 0, 2)).toEqual(["b", "c", "a", "d"]);
    expect(moveId(["a", "b", "c"], 2, 0)).toEqual(["c", "a", "b"]);
    expect(moveId(["a", "b", "c"], 1, 99)).toEqual(["a", "c", "b"]);
    expect(moveId(["a", "b"], 5, 0)).toEqual(["a", "b"]);
  });

  it("knows when nothing moved", () => {
    expect(sameOrder(["a", "b"], ["a", "b"])).toBe(true);
    expect(sameOrder(["a", "b"], ["b", "a"])).toBe(false);
  });
});

describe("splitting at the playhead", () => {
  it("maps film time to the clip's source, with its in point and speed", () => {
    expect(splitPoint(span("s", 10, 14, 2), { speed: 1 }, 11)).toBe(3);
    expect(splitPoint(span("s", 10, 14, 2), { speed: 2 }, 11)).toBe(4);
  });

  it("refuses outside the clip and too close to an end", () => {
    const s = span("s", 10, 14);
    expect(splitPoint(s, { speed: 1 }, 9)).toBeNull();
    expect(splitPoint(s, { speed: 1 }, 14)).toBeNull();
    expect(splitPoint(s, { speed: 1 }, 10.05)).toBeNull();
    expect(splitPoint(s, { speed: 1 }, 13.95)).toBeNull();
  });

  it("keeps both halves of a picture at least half a second", () => {
    const s = span("p", 0, 3);
    expect(splitPoint(s, { speed: 1, holdStill: true }, 0.3)).toBeNull();
    expect(splitPoint(s, { speed: 1, holdStill: true }, 1)).toBe(1);
  });

  it("finds the shot on screen, the later one in a crossfade", () => {
    const spans = [span("a", 0, 4), span("b", 3.5, 8)];
    expect(shotAt(spans, 1)?.id).toBe("a");
    expect(shotAt(spans, 3.7)?.id).toBe("b");
    expect(shotAt(spans, 8)?.id).toBe("b");
    expect(shotAt([], 1)).toBeNull();
  });
});

describe("light preview copies in the player", () => {
  const cut: RoughCut = {
    total: 8, missing: 0, drafts: 0, brand: null, lead: 0, shotsEnd: 8, captions: [],
    pieces: [
      { shotId: "a", index: 0, title: "a", start: 0, end: 4, duration: 4, sourceIn: 0, speed: 1, fadeIn: 0, media: { kind: "clip", clip: "media/a.mov", still: null }, draft: false, quality: null },
      { shotId: "b", index: 1, title: "b", start: 4, end: 8, duration: 4, sourceIn: 0, speed: 1, fadeIn: 0, media: { kind: "clip", clip: "media/b.mp4", still: null }, draft: false, quality: null },
    ],
    sounds: [
      { id: "native:a", kind: "native", path: "media/a.mov", start: 0, duration: 4, offset: 0, rate: 1, gain: 1, fadeIn: 0, fadeOut: 0, duck: false, loop: false },
      { id: "native:b", kind: "native", path: "media/b.mp4", start: 4, duration: 4, offset: 0, rate: 1, gain: 1, fadeIn: 0, fadeOut: 0, duck: false, loop: false },
    ],
  };

  it("waits for every clip before the first answer", () => {
    const { cut: out, waiting } = withPreviewCopies(cut, null);
    expect([...waiting]).toEqual(["a", "b"]);
    expect(out.pieces.every((p) => p.media.kind === "none")).toBe(true);
    expect(out.sounds).toEqual([]);
  });

  it("plays the copy in place of the clip, the clip itself when it needs none", () => {
    const { cut: out, waiting } = withPreviewCopies(cut, {
      "media/a.mov": { state: "ready", proxy: "cache/proxies/x-v1.mp4" },
      "media/b.mp4": { state: "none", proxy: null },
    });
    expect(waiting.size).toBe(0);
    expect(out.pieces.map((p) => (p.media.kind === "clip" ? p.media.clip : null))).toEqual(["cache/proxies/x-v1.mp4", "media/b.mp4"]);
    expect(out.sounds.map((s) => s.path)).toEqual(["cache/proxies/x-v1.mp4", "media/b.mp4"]);
  });

  it("leaves a clip whose copy is being made blank and silent, and keeps asking", () => {
    const copies = { "media/a.mov": { state: "running" as const, proxy: null }, "media/b.mp4": { state: "none" as const, proxy: null } };
    const { cut: out, waiting } = withPreviewCopies(cut, copies);
    expect([...waiting]).toEqual(["a"]);
    expect(out.pieces[0].media.kind).toBe("none");
    expect(out.sounds.map((s) => s.id)).toEqual(["native:b"]);
    expect(copiesPending(copies)).toBe(true);
    expect(copiesPending({})).toBe(false);
  });
});

describe("numbers", () => {
  it("formats a clock", () => {
    expect(formatClock(0)).toBe("0:00.0");
    expect(formatClock(65.24)).toBe("1:05.2");
    expect(formatClock(725)).toBe("12:05");
    expect(formatClock(Number.NaN)).toBe("0:00.0");
  });

  it("maps volume percent and dB both ways", () => {
    expect(dbToPercent(0)).toBe(100);
    expect(dbToPercent(-6)).toBe(50);
    expect(dbToPercent(-60)).toBe(0);
    expect(percentToDb(0)).toBe(-60);
    expect(percentToDb(100)).toBe(0);
    expect(percentToDb(50)).toBeCloseTo(-6, 0);
  });

  it("names the next variant", () => {
    expect(nextVariantName("Holiday", [])).toBe("Holiday 2");
    expect(nextVariantName("Holiday 2", ["Holiday 2"])).toBe("Holiday 3");
  });
});

describe("variants and the Editor tab", () => {
  it("groups each variant right after its original", () => {
    const card = (id: string, variantOf: string | null = null) => ({ id, project: { variantOf } });
    const out = groupVariants([card("v1", "a"), card("b"), card("a"), card("v2", "a"), card("orphan", "gone")]);
    expect(out.map((c) => c.id)).toEqual(["b", "a", "v1", "v2", "orphan"]);
  });

  it("opens an Editor project on the Editor in place of tabs it does not show", () => {
    expect(shownTab({ editor: true }, "overview")).toBe("editor");
    expect(shownTab({ editor: true }, "timeline")).toBe("timeline");
    expect(shownTab({ editor: false }, "overview")).toBe("overview");
    expect(shownTab(null, "shots")).toBe("shots");
  });
});
