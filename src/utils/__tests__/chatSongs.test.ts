import { describe, expect, it } from "vitest";
import { isChatSong, songReference } from "../chatSongs";

describe("chat songs", () => {
  it("knows a song by its extension", () => {
    expect(isChatSong("My Track.MP3")).toBe(true);
    expect(isChatSong("clip.mp4")).toBe(false);
  });

  it("keeps a file name from closing the reference line", () => {
    expect(songReference('a"] x.mp3', "upload:0123456789ab")).toBe('[Attached song "a x.mp3": upload:0123456789ab]');
  });
});
