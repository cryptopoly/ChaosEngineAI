import { afterEach, describe, expect, it, vi } from "vitest";
import { showClip, watchClipElsewhere, type LeftClip } from "../clipPlayback";

/** A player as the page has it: taken out of the page it stops by itself, and tells so a moment later. */
class Player extends EventTarget {
  paused = true;
  currentTime = 0;
  muted = true;
  isConnected = true;
  refuseSound = false;
  play() {
    if (this.refuseSound && !this.muted) return Promise.reject(Object.assign(new Error("no"), { name: "NotAllowedError" }));
    this.paused = false;
    this.dispatchEvent(new Event("play"));
    return Promise.resolve();
  }
  pause() {
    this.paused = true;
    this.dispatchEvent(new Event("pause"));
  }
  takeOut() {
    this.isConnected = false;
    this.pause();
  }
}
const player = (over: Partial<Player> = {}) => Object.assign(new Player(), over);
const left = (over: Partial<LeftClip> = {}): LeftClip => ({ time: 0, playing: true, muted: true, shown: false, ...over });
const show = (video: Player, how: LeftClip) => showClip(video as unknown as HTMLVideoElement, how);

describe("a clip that comes on the screen and goes off it (PF-3)", () => {
  it("plays from where it was left, and stops when it goes", () => {
    const video = player();
    const how = left({ time: 4 });
    const hide = show(video, how);
    expect([video.paused, video.currentTime, how.shown]).toEqual([false, 4, true]);
    video.currentTime = 6;
    video.muted = false;
    hide();
    expect(video.paused).toBe(true);
    expect(how).toMatchObject({ time: 6, playing: true, muted: false });
  });

  it("plays again when its player was taken out of the page before it was told to stop", () => {
    const video = player();
    const how = left();
    const hide = show(video, how);
    video.takeOut();
    hide();
    expect(how.playing).toBe(true);
    const next = player();
    show(next, how);
    expect(next.paused).toBe(false);
  });

  it("stays stopped when the person stopped it, taken out or not", () => {
    for (const takenOut of [false, true]) {
      const video = player();
      const how = left();
      const hide = show(video, how);
      video.pause();
      if (takenOut) video.takeOut();
      hide();
      expect(how.playing).toBe(false);
      const next = player();
      show(next, how);
      expect(next.paused).toBe(true);
    }
  });

  it("plays without sound when the browser refuses to start it with sound", async () => {
    const video = player({ refuseSound: true });
    show(video, left({ muted: false }));
    await vi.waitFor(() => expect(video.paused).toBe(false));
    expect(video.muted).toBe(true);
  });
});

describe("a clip in full screen or in its own small window", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("counts as watched until that ends", () => {
    const page = Object.assign(new EventTarget(), { fullscreenElement: null as unknown, pictureInPictureElement: null as unknown });
    vi.stubGlobal("document", page);
    const video = player();
    const said: boolean[] = [];
    const stop = watchClipElsewhere(video as unknown as HTMLVideoElement, (elsewhere) => said.push(elsewhere));
    page.pictureInPictureElement = video;
    video.dispatchEvent(new Event("enterpictureinpicture"));
    page.pictureInPictureElement = null;
    video.dispatchEvent(new Event("leavepictureinpicture"));
    page.fullscreenElement = video;
    page.dispatchEvent(new Event("fullscreenchange"));
    page.fullscreenElement = null;
    page.dispatchEvent(new Event("fullscreenchange"));
    expect(said).toEqual([true, false, true, false]);
    stop();
    page.fullscreenElement = video;
    page.dispatchEvent(new Event("fullscreenchange"));
    expect(said).toHaveLength(4);
  });
});
