import { describe, expect, it } from "vitest";
import { KEEP_IDLE_CLIPS, parkClip, unparkClip } from "../idleClips";

describe("clips out of sight (PF-3)", () => {
  it("keeps the last few and frees the one out of sight longest", () => {
    const freed: number[] = [];
    const releases = Array.from({ length: KEEP_IDLE_CLIPS + 3 }, (_, i) => () => { freed.push(i); });
    releases.slice(0, KEEP_IDLE_CLIPS).forEach(parkClip);
    expect(freed).toEqual([]);
    unparkClip(releases[0]); // scrolled back into view
    parkClip(releases[KEEP_IDLE_CLIPS]);
    expect(freed).toEqual([]);
    parkClip(releases[KEEP_IDLE_CLIPS + 1]);
    parkClip(releases[KEEP_IDLE_CLIPS + 2]);
    expect(freed).toEqual([1, 2]);
    releases.forEach(unparkClip);
  });
});
