/** How a gallery clip starts, stops and is remembered. No React here: `useGalleryClip` says when. */

/** How a clip was when it was last on the screen. */
export interface LeftClip {
  time: number;
  playing: boolean;
  muted: boolean;
  shown: boolean;
}

/** The clip is on the screen now: it goes on as it was left. The answer stops it again. */
export function showClip(video: HTMLVideoElement, left: LeftClip): () => void {
  if (video.currentTime === 0) video.currentTime = left.time;
  video.muted = left.muted;
  left.shown = true;
  // Asked as it happens: a player taken out of the page has stopped by itself, which says nothing about the person.
  const heard = () => {
    if (video.isConnected) left.playing = !video.paused;
  };
  video.addEventListener("play", heard);
  video.addEventListener("pause", heard);
  if (left.playing) {
    video.play().catch((err: unknown) => {
      // A browser can refuse to start a clip with sound by itself; it may still play without.
      if ((err as DOMException | null)?.name !== "NotAllowedError" || video.muted) return;
      video.muted = true;
      void video.play().catch(() => undefined);
    });
  }
  return () => {
    video.removeEventListener("play", heard);
    video.removeEventListener("pause", heard);
    left.time = video.currentTime;
    left.muted = video.muted;
    video.pause();
  };
}

/** Says when the clip goes to full screen or picture in picture and when it comes back: there it is watched, wherever its card is. */
export function watchClipElsewhere(video: HTMLVideoElement, changed: (elsewhere: boolean) => void): () => void {
  const look = () => changed(document.fullscreenElement === video || document.pictureInPictureElement === video);
  video.addEventListener("enterpictureinpicture", look);
  video.addEventListener("leavepictureinpicture", look);
  document.addEventListener("fullscreenchange", look);
  return () => {
    video.removeEventListener("enterpictureinpicture", look);
    video.removeEventListener("leavepictureinpicture", look);
    document.removeEventListener("fullscreenchange", look);
  };
}
