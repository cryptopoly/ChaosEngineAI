/**
 * A saved clip as the shared library card (D0180). The card shows the clip's poster frame, a small picture
 * the backend makes once; the clip itself is fetched only when it is going to play (Auto-Play on and the
 * card in view, the play mark pressed, or the card opened large). Before B1391 every card fetched its whole
 * clip just to show a first frame.
 */
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { ActionMenuItem } from "../../components/ActionMenu";
import { MediaLibraryCard } from "../../components/MediaLibraryCard";
import { ProjectChip } from "../../components/ProjectFilter";
import { SoundBadge } from "../../components/SoundBadge";
import { VideoSoundToggle } from "../../components/VideoSoundToggle";
import { fetchVideoOutputBlobUrl } from "../../api";
import type { VideoOutputArtifact } from "../../types";
import { formatImageTimestamp, number } from "../../utils";
import { useVideoPoster } from "./useVideoPoster";

const CLIP_UNMUTED_EVENT = "chaosengine:gallery-clip-unmuted";

export interface VideoGalleryCardProps {
  artifact: VideoOutputArtifact;
  videoBusy: boolean;
  expanded: boolean;
  /** Play clips by themselves as their cards come into view. */
  autoPlay: boolean;
  locale: string;
  onToggleExpanded: (artifactId: string) => void;
  onRevealPath: (path: string) => void;
  onDelete: (artifactId: string) => void;
  /** Upscale this; offered for a clip with a file. */
  onUpscale?: () => void;
  /** More menu items, before Delete (Use in storyboard). */
  menuExtra?: ActionMenuItem[];
  footer?: ReactNode;
}

function PlayMark() {
  return (
    <span aria-hidden="true">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" focusable="false">
        <path d="M8 5v14l11-7z" />
      </svg>
    </span>
  );
}

export function VideoGalleryCard({
  artifact,
  videoBusy,
  expanded,
  autoPlay,
  locale,
  onToggleExpanded,
  onRevealPath,
  onDelete,
  onUpscale,
  menuExtra = [],
  footer,
}: VideoGalleryCardProps) {
  const { t } = useTranslation("studio");
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const activeUrlRef = useRef<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [soundMuted, setSoundMuted] = useState(true);
  const [asked, setAsked] = useState(false);
  // A card waits until it scrolls into view before it fetches anything; once seen it stays seen.
  const cardRef = useRef<HTMLElement | null>(null);
  const [near, setNear] = useState(false);
  useEffect(() => {
    if (near) return undefined;
    const card = cardRef.current;
    if (!card || typeof IntersectionObserver === "undefined") {
      setNear(true);
      return undefined;
    }
    const seen = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        setNear(true);
        seen.disconnect();
      }
    }, { rootMargin: "300px" });
    seen.observe(card);
    return () => seen.disconnect();
  }, [near]);

  const poster = useVideoPoster(artifact.artifactId, near);
  // The whole clip: only when it is going to play. Once fetched it stays (turning Auto-Play off pauses it).
  const wanted = near && (autoPlay || asked || expanded);
  const [fetching, setFetching] = useState(false);
  useEffect(() => {
    if (wanted) setFetching(true);
  }, [wanted]);

  useEffect(() => {
    if (!fetching) return undefined;
    let cancelled = false;
    setLoadError(null);
    fetchVideoOutputBlobUrl(artifact.artifactId)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        if (activeUrlRef.current) URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = url;
        setVideoUrl(url);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoadError(err instanceof Error ? err.message : t("videoGallery.card.loadError", { defaultValue: "Could not load video." }));
      });
    return () => {
      cancelled = true;
      if (activeUrlRef.current) {
        URL.revokeObjectURL(activeUrlRef.current);
        activeUrlRef.current = null;
      }
    };
  }, [artifact.artifactId, t, fetching]);

  const playing = autoPlay || asked;
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !videoUrl) return;
    if (!playing) {
      video.pause();
      return;
    }
    video.muted = true;
    void video.play().catch(() => {
      // Browser autoplay rules can still refuse playback in edge cases.
    });
  }, [playing, videoUrl]);
  // Auto-Play switched off stops the clips that were asked for one by one too.
  useEffect(() => {
    if (!autoPlay) setAsked(false);
  }, [autoPlay]);

  // Follow the player's own volume control, and let only one clip speak at a time.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const sync = () => setSoundMuted(video.muted || video.volume === 0);
    const muteWhenAnotherSpeaks = (event: Event) => {
      if ((event as CustomEvent<string>).detail !== artifact.artifactId) video.muted = true;
    };
    video.addEventListener("volumechange", sync);
    window.addEventListener(CLIP_UNMUTED_EVENT, muteWhenAnotherSpeaks);
    return () => {
      video.removeEventListener("volumechange", sync);
      window.removeEventListener(CLIP_UNMUTED_EVENT, muteWhenAnotherSpeaks);
    };
  }, [videoUrl, artifact.artifactId]);

  const toggleSound = () => {
    const video = videoRef.current;
    if (!video) return;
    video.muted = !video.muted;
    if (!video.muted) {
      if (video.volume === 0) video.volume = 1;
      window.dispatchEvent(new CustomEvent(CLIP_UNMUTED_EVENT, { detail: artifact.artifactId }));
    }
  };

  const clipSeconds = artifact.clipDurationSeconds || artifact.numFrames / Math.max(1, artifact.fps);
  const waitingText = loadError ?? (fetching ? t("videoGallery.card.loading", { defaultValue: "Loading clip..." }) : null);
  const media = videoUrl ? (
    <div className="video-output-stage">
      <video
        ref={videoRef}
        className="video-output-preview"
        src={videoUrl}
        poster={poster.url ?? undefined}
        controls
        loop
        muted
        playsInline
        autoPlay={playing}
        preload="metadata"
      />
      {artifact.hasAudio ? <VideoSoundToggle muted={soundMuted} onToggle={toggleSound} /> : null}
    </div>
  ) : (
    <>
      {poster.url ? <img src={poster.url} alt={artifact.prompt} data-testid="video-gallery-poster" /> : null}
      {waitingText ? (
        <span className="muted-text gallery-card__wait">{waitingText}</span>
      ) : (
        <button
          type="button"
          className="gallery-card__play"
          aria-label={t("videoGallery.card.play", { defaultValue: "Play clip" })}
          title={t("videoGallery.card.play", { defaultValue: "Play clip" })}
          onClick={() => setAsked(true)}
        >
          <PlayMark />
        </button>
      )}
    </>
  );

  const figures = [
    t("videoGallery.card.meta.frames", { defaultValue: "{count, plural, one {# frame} other {# frames}}", count: artifact.numFrames }),
    t("videoGallery.card.meta.fps", { defaultValue: "{fps} fps", fps: artifact.fps }),
    t("videoGallery.card.meta.clipSeconds", { defaultValue: "{seconds}s clip", seconds: number(clipSeconds) }),
    t("videoGallery.card.meta.steps", { defaultValue: "{count, plural, one {# step} other {# steps}}", count: artifact.steps }),
    t("videoGallery.card.meta.cfg", { defaultValue: "CFG {value}", value: artifact.guidance }),
    t("videoGallery.card.meta.seed", { defaultValue: "Seed {value}", value: artifact.seed }),
    t("videoGallery.card.meta.render", { defaultValue: "{seconds}s render", seconds: number(artifact.durationSeconds) }),
  ].join(" · ");

  return (
    <MediaLibraryCard
      cardRef={cardRef}
      className={`video-output-card${expanded ? " gallery-card--expanded" : ""}`}
      media={media}
      // Titled by what was asked for, cut to two lines; the model and engine are in the meta line (MEDIA-23).
      title={artifact.prompt ? <span className="gallery-card__prompt-title" title={artifact.prompt}>{artifact.prompt}</span> : artifact.modelName}
      meta={[artifact.prompt ? artifact.modelName : null, artifact.runtimeLabel, formatImageTimestamp(artifact.createdAt, locale)].filter(Boolean).join(" · ")}
      chips={
        artifact.runtimeLabel || artifact.hasAudio || artifact.projectName ? (
          <>
            <ProjectChip name={artifact.projectName} />
            {artifact.runtimeLabel ? (
              <span className="badge muted">
                {artifact.width} × {artifact.height}
              </span>
            ) : null}
            {artifact.hasAudio ? <SoundBadge /> : null}
          </>
        ) : null
      }
      detail={figures}
      body={artifact.runtimeNote ? <p className="muted-text gallery-card__note">{artifact.runtimeNote}</p> : null}
      buttons={[
        {
          id: "expand",
          label: expanded
            ? t("videoGallery.card.collapse", { defaultValue: "Collapse" })
            : t("videoGallery.card.expand", { defaultValue: "Expand" }),
          onClick: () => onToggleExpanded(artifact.artifactId),
        },
        ...(artifact.videoPath
          ? [
              {
                id: "reveal",
                label: t("videoGallery.card.revealFile", { defaultValue: "Reveal file" }),
                onClick: () => onRevealPath(artifact.videoPath as string),
              },
            ]
          : []),
        ...(artifact.videoPath && onUpscale
          ? [{ id: "upscale", label: t("videoGallery.card.upscale", { defaultValue: "Upscale this" }), onClick: onUpscale }]
          : []),
      ]}
      menu={[
        ...menuExtra,
        {
          id: "delete",
          label: t("videoGallery.card.delete", { defaultValue: "Delete" }),
          danger: true,
          disabled: videoBusy,
          onSelect: () => onDelete(artifact.artifactId),
        },
      ]}
      menuLabel={t("videoGallery.card.more", { defaultValue: "More actions" })}
      footer={footer}
    />
  );
}
