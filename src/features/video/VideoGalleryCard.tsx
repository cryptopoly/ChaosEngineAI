/**
 * A saved clip as the shared library card (D0180). The card shows the clip's poster frame, a small picture
 * the backend makes once; the clip itself is fetched only when it is going to play (Auto-Play on and the
 * card in view, the play mark pressed, or the card opened large) and plays only on the screen
 * (`useGalleryClip`). Before B1391 every card fetched its whole clip just to show a first frame.
 */
import { useRef, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { ActionMenuItem } from "../../components/ActionMenu";
import { MediaLibraryCard } from "../../components/MediaLibraryCard";
import { ProjectChip } from "../../components/ProjectFilter";
import { SoundBadge } from "../../components/SoundBadge";
import { VideoSoundToggle } from "../../components/VideoSoundToggle";
import type { VideoOutputArtifact } from "../../types";
import { formatImageTimestamp, number } from "../../utils";
import { useGalleryClip } from "./useGalleryClip";
import { useVideoPoster } from "./useVideoPoster";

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
  /** Puts the clip's settings in the Studio's form. */
  onUseSettings?: () => void;
  /** Said on the card, under its figures (the clip's model is not installed). */
  notice?: string;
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
  onUseSettings,
  notice,
  onUpscale,
  menuExtra = [],
  footer,
}: VideoGalleryCardProps) {
  const { t } = useTranslation("studio");
  const cardRef = useRef<HTMLElement | null>(null);
  const clip = useGalleryClip(artifact.artifactId, cardRef, autoPlay, expanded);
  // A card waits until it comes near the screen before it fetches anything.
  const poster = useVideoPoster(artifact.artifactId, clip.near);

  const clipSeconds = artifact.clipDurationSeconds || artifact.numFrames / Math.max(1, artifact.fps);
  const loading = clip.waiting && !clip.returning ? t("videoGallery.card.loading", { defaultValue: "Loading clip..." }) : null;
  const waitingText = clip.error === null ? loading : clip.error || t("videoGallery.card.loadError", { defaultValue: "Could not load video." });
  const media = clip.url ? (
    <div className="video-output-stage">
      <video
        ref={clip.videoRef}
        className="video-output-preview"
        src={clip.url}
        poster={poster.url ?? undefined}
        controls
        loop
        muted
        playsInline
        preload="metadata"
      />
      {artifact.hasAudio ? <VideoSoundToggle muted={clip.muted} onToggle={clip.toggleSound} /> : null}
    </div>
  ) : (
    <>
      {poster.url ? <img src={poster.url} alt={artifact.prompt} data-testid="video-gallery-poster" /> : null}
      {waitingText ? <span className="muted-text gallery-card__wait">{waitingText}</span> : null}
      {waitingText === null && !clip.waiting ? (
        <button
          type="button"
          className="gallery-card__play"
          aria-label={t("videoGallery.card.play", { defaultValue: "Play clip" })}
          title={t("videoGallery.card.play", { defaultValue: "Play clip" })}
          onClick={clip.play}
        >
          <PlayMark />
        </button>
      ) : null}
    </>
  );

  const figures = [
    t("videoGallery.card.meta.frames", { defaultValue: "{count, plural, one {# frame} other {# frames}}", count: artifact.numFrames }),
    t("videoGallery.card.meta.fps", { defaultValue: "{fps} fps", fps: artifact.fps }),
    t("videoGallery.card.meta.clipSeconds", { defaultValue: "{seconds}s clip", seconds: number(clipSeconds) }),
    t("videoGallery.card.meta.steps", { defaultValue: "{count, plural, one {# step} other {# steps}}", count: artifact.steps }),
    // 1 or less is no guidance: the model ran without it.
    ...(artifact.guidance > 1 ? [t("videoGallery.card.meta.cfg", { defaultValue: "CFG {value}", value: artifact.guidance })] : []),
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
      body={
        notice || artifact.runtimeNote ? (
          <>
            {notice ? <p className="muted-text gallery-card__note" role="status">{notice}</p> : null}
            {artifact.runtimeNote ? <p className="muted-text gallery-card__note">{artifact.runtimeNote}</p> : null}
          </>
        ) : null
      }
      buttons={[
        ...(onUseSettings
          ? [{
              id: "use-settings",
              label: t("common:imageOutputCard.useSameSettings", { defaultValue: "Use same settings" }),
              onClick: onUseSettings,
              disabled: videoBusy,
            }]
          : []),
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
