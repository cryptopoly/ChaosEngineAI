/**
 * When a gallery card fetches its clip, plays it and lets it go (PF-3). The clip is fetched as the card comes near
 * the screen and plays only while the card is on it and the window shows; scrolled past, it stops, and once a few
 * newer clips are out of sight too its file is freed (`idleClips`). It comes back where it was left: the place, the
 * sound, and stopped when the person had stopped it. Before, a card once seen kept playing: 163 clips after a
 * scroll through 300.
 */
import { useEffect, useRef, useState, useSyncExternalStore, type RefObject } from "react";
import { fetchVideoOutputBlobUrl } from "../../api";
import { parkClip, unparkClip } from "./idleClips";

const CLIP_UNMUTED_EVENT = "chaosengine:gallery-clip-unmuted";

function useOnScreen(target: RefObject<Element | null>, rootMargin: string): boolean {
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = target.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setSeen(true);
      return undefined;
    }
    const observer = new IntersectionObserver((entries) => setSeen(entries[entries.length - 1].isIntersecting), { rootMargin });
    observer.observe(el);
    return () => observer.disconnect();
  }, [target, rootMargin]);
  return seen;
}

function onVisibilityChange(changed: () => void): () => void {
  document.addEventListener("visibilitychange", changed);
  return () => document.removeEventListener("visibilitychange", changed);
}

/** Full screen or picture in picture: the clip is watched outside its card, so the card being out of sight means nothing. */
function watchedElsewhere(video: HTMLVideoElement | null): boolean {
  return video !== null && (document.fullscreenElement === video || document.pictureInPictureElement === video);
}

export interface GalleryClip {
  /** The card is on the screen or close to it: its poster may be fetched. */
  near: boolean;
  videoRef: RefObject<HTMLVideoElement>;
  url: string | null;
  error: string | null;
  /** The clip was asked for (by the person, or by Auto-play) and is not here yet. */
  waiting: boolean;
  /** Its file was freed and is on its way again: the poster stands in, with no word about loading. */
  returning: boolean;
  muted: boolean;
  play: () => void;
  toggleSound: () => void;
}

export function useGalleryClip(artifactId: string, card: RefObject<HTMLElement | null>, autoPlay: boolean, expanded: boolean): GalleryClip {
  const near = useOnScreen(card, "300px");
  const inView = useOnScreen(card, "0px");
  const windowShown = useSyncExternalStore(onVisibilityChange, () => document.visibilityState !== "hidden", () => true);
  const onScreen = inView && windowShown;
  const [asked, setAsked] = useState(false);
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [muted, setMuted] = useState(true);
  const videoRef = useRef<HTMLVideoElement>(null);
  const playing = autoPlay || asked;
  /** How the clip was when it was last on the screen. */
  const left = useRef({ time: 0, playing, muted: true, shown: false });

  // Auto-play switched off stops the clips that were asked for one by one too.
  useEffect(() => {
    if (!autoPlay) setAsked(false);
  }, [autoPlay]);

  const wanted = near && (playing || expanded);
  useEffect(() => {
    if (!wanted || url) return undefined;
    // A card scrolled past before its clip came gives its turn to the cards now on the screen.
    const stop = new AbortController();
    setError(null);
    fetchVideoOutputBlobUrl(artifactId, stop.signal)
      .then((made) => (stop.signal.aborted ? URL.revokeObjectURL(made) : setUrl(made)))
      .catch((err: unknown) => {
        if (!stop.signal.aborted) setError(err instanceof Error ? err.message : "");
      });
    return () => stop.abort();
  }, [artifactId, wanted, url]);
  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);
  useEffect(() => {
    if (!url || near || watchedElsewhere(videoRef.current)) return undefined;
    const release = () => setUrl(null);
    parkClip(release);
    return () => unparkClip(release);
  }, [url, near]);

  useEffect(() => {
    left.current.playing = playing;
  }, [playing]);
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !url || !onScreen) return undefined;
    const back = left.current;
    if (video.currentTime === 0) video.currentTime = back.time;
    video.muted = back.muted;
    back.shown = true;
    if (back.playing) {
      video.play().catch((err: unknown) => {
        // A browser can refuse to start a clip with sound by itself; it may still play without.
        if ((err as DOMException | null)?.name !== "NotAllowedError" || video.muted) return;
        video.muted = true;
        void video.play().catch(() => undefined);
      });
    }
    return () => {
      Object.assign(back, { time: video.currentTime, playing: !video.paused, muted: video.muted });
      if (!watchedElsewhere(video)) video.pause();
    };
  }, [url, onScreen, playing]);

  // Follow the player's own volume control, and let only one clip speak at a time.
  useEffect(() => {
    const video = videoRef.current;
    const sync = () => video && setMuted(video.muted || video.volume === 0);
    const muteWhenAnotherSpeaks = (event: Event) => {
      if ((event as CustomEvent<string>).detail === artifactId) return;
      left.current.muted = true;
      if (video) video.muted = true;
    };
    video?.addEventListener("volumechange", sync);
    window.addEventListener(CLIP_UNMUTED_EVENT, muteWhenAnotherSpeaks);
    return () => {
      video?.removeEventListener("volumechange", sync);
      window.removeEventListener(CLIP_UNMUTED_EVENT, muteWhenAnotherSpeaks);
    };
  }, [url, artifactId]);

  const toggleSound = () => {
    const video = videoRef.current;
    if (!video) return;
    video.muted = !video.muted;
    if (!video.muted) {
      if (video.volume === 0) video.volume = 1;
      window.dispatchEvent(new CustomEvent(CLIP_UNMUTED_EVENT, { detail: artifactId }));
    }
  };

  const waiting = wanted && !url && error === null;
  return { near, videoRef, url, error, waiting, returning: waiting && left.current.shown, muted, play: () => setAsked(true), toggleSound };
}
