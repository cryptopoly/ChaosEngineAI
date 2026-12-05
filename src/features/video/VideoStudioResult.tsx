/**
 * The Video Studio's result area (D0173): the latest saved clip beside the form, with Use settings,
 * Upscale and a menu, then the few clips before it and a way into the gallery. The clips are the
 * Video gallery's own list, so a clip made here shows as soon as it is saved.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoOutputBlobUrl } from "../../api";
import type { ActionMenuItem } from "../../components/ActionMenu";
import { StudioResultArea } from "../../components/studio/StudioResultArea";
import { summaryLine } from "../../components/studioSummary";
import type { VideoOutputArtifact } from "../../types";
import { number } from "../../utils";
import { requestUpscale } from "../videoupscale/upscaleSource";
import type { VideoStudioTabProps } from "./videoStudioProps";

/** Clips in the strip, the latest included. Each is fetched whole, so the strip stays short. */
export const RECENT_CLIPS = 4;

/**
 * A saved clip as an object URL. The file route needs the API token, which a plain
 * `<video src>` cannot send, so the file is fetched and handed over as a blob.
 */
function useClipUrl(artifactId: string | null): { url: string | null; failed: boolean } {
  const [state, setState] = useState<{ id: string | null; url: string | null; failed: boolean }>({ id: null, url: null, failed: false });
  const active = useRef<string | null>(null);
  useEffect(() => {
    if (!artifactId) return undefined;
    let cancelled = false;
    fetchVideoOutputBlobUrl(artifactId)
      .then((url) => {
        if (cancelled) return URL.revokeObjectURL(url);
        active.current = url;
        setState({ id: artifactId, url, failed: false });
      })
      .catch(() => {
        if (!cancelled) setState({ id: artifactId, url: null, failed: true });
      });
    return () => {
      cancelled = true;
      if (active.current) URL.revokeObjectURL(active.current);
      active.current = null;
    };
  }, [artifactId]);
  return state.id === artifactId ? { url: state.url, failed: state.failed } : { url: null, failed: false };
}

function Clip({ artifact, thumb = false }: { artifact: VideoOutputArtifact; thumb?: boolean }) {
  const { t } = useTranslation("studio");
  const { url, failed } = useClipUrl(artifact.artifactId);
  if (!url) {
    return thumb ? (
      <span className="video-studio__thumb-wait" aria-hidden="true" />
    ) : (
      <p className="muted-text video-studio__clip-wait">
        {failed
          ? t("videoGallery.card.loadError", { defaultValue: "Could not load video." })
          : t("videoGallery.card.loading", { defaultValue: "Loading clip..." })}
      </p>
    );
  }
  return thumb ? (
    <video src={url} muted playsInline preload="metadata" tabIndex={-1} />
  ) : (
    <video src={url} controls loop muted playsInline autoPlay preload="metadata" data-testid="video-studio-latest" />
  );
}

export function VideoStudioResult({ p, hasModels }: { p: VideoStudioTabProps; hasModels: boolean }) {
  const { t } = useTranslation("studio");
  const recent = (p.videoOutputs ?? []).slice(0, RECENT_CLIPS);
  const latestId = recent[0]?.artifactId ?? null;
  const [picked, setPicked] = useState<string | null>(null);
  // A clip that has just been saved takes the stage.
  useEffect(() => setPicked(null), [latestId]);
  const shown = recent.find((artifact) => artifact.artifactId === picked) ?? recent[0] ?? null;

  function useSettings(artifact: VideoOutputArtifact) {
    p.onVideoPromptChange(artifact.prompt);
    p.onVideoWidthChange(artifact.width);
    p.onVideoHeightChange(artifact.height);
    p.onVideoNumFramesChange(artifact.numFrames);
    p.onVideoFpsChange(artifact.fps);
    p.onVideoUseRandomSeedChange(false);
    p.onVideoSeedInputChange(String(artifact.seed));
    // Steps and guidance belong to the model that made the clip.
    if (artifact.modelId === p.selectedVideoVariant?.id) {
      p.onVideoStepsChange(artifact.steps);
      p.onVideoGuidanceChange(artifact.guidance);
      if (typeof artifact.negativePrompt === "string") p.onVideoNegativePromptChange(artifact.negativePrompt);
    }
  }

  const path = shown?.videoPath ?? null;
  const menu: ActionMenuItem[] =
    shown && path && p.onRevealPath
      ? [{ id: "reveal", label: t("videoGallery.card.revealFile", { defaultValue: "Reveal File" }), onSelect: () => p.onRevealPath?.(path) }]
      : [];

  return (
    <StudioResultArea
      label={t("videoStudio.result.label", { defaultValue: "Latest clip" })}
      media={shown ? <Clip key={shown.artifactId} artifact={shown} /> : null}
      caption={
        shown
          ? summaryLine([
              shown.prompt,
              shown.modelName,
              t("studioKit.summary.size", { defaultValue: "{width} × {height}", width: shown.width, height: shown.height }),
              t("videoGallery.card.meta.clipSeconds", {
                defaultValue: "{seconds}s clip",
                seconds: number(shown.clipDurationSeconds || shown.numFrames / Math.max(1, shown.fps)),
              }),
              t("videoGallery.card.meta.render", { defaultValue: "{seconds}s render", seconds: number(shown.durationSeconds) }),
            ])
          : undefined
      }
      actions={
        shown
          ? [
              {
                id: "use-settings",
                label: t("videoStudio.result.useSettings", { defaultValue: "Use settings" }),
                disabled: p.videoBusy,
                onSelect: () => useSettings(shown),
              },
              {
                id: "upscale",
                label: t("videoGallery.card.upscale", { defaultValue: "Upscale this" }),
                disabled: !path,
                onSelect: () => {
                  if (!path) return;
                  requestUpscale({ path, artifactId: shown.artifactId, width: shown.width, height: shown.height });
                  p.onActiveTabChange("video-upscale");
                },
              },
            ]
          : undefined
      }
      menu={menu}
      recent={recent.map((artifact) => ({ id: artifact.artifactId, label: artifact.prompt, thumb: <Clip artifact={artifact} thumb /> }))}
      selectedId={shown?.artifactId ?? null}
      onSelect={setPicked}
      onOpenGallery={() => p.onActiveTabChange("video-gallery")}
      emptyText={
        hasModels
          ? t("videoStudio.result.empty", { defaultValue: "Your clips show here. Write a prompt and press Generate video." })
          : t("videoStudio.result.emptyNoModel", { defaultValue: "Your clips show here once a video model is installed." })
      }
    />
  );
}
