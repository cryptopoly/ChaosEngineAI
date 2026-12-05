/**
 * The Video Studio's result area (D0173): the latest saved clip beside the form, with Use settings,
 * Upscale and a menu, then the few clips before it and a way into the gallery. The clips are the
 * Video gallery's own list, so a clip made here shows as soon as it is saved.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoOutputBlobUrl } from "../../api";
import type { ActionMenuItem } from "../../components/ActionMenu";
import { StudioResultArea } from "../../components/studio/StudioResultArea";
import { summaryLine } from "../../components/studioSummary";
import type { VideoOutputArtifact } from "../../types";
import { number } from "../../utils";
import { requestUpscale } from "../videoupscale/upscaleSource";
import type { VideoStudioTabProps } from "./videoStudioProps";
import { useVideoPoster } from "./useVideoPoster";

/** Clips in the strip, the latest included. A thumbnail is the clip's poster frame; only the clip on the stage is fetched whole (B1391). */
export const RECENT_CLIPS = 4;

/** One fetch per clip however many players show it (the stage and its thumbnail), freed when the last one goes. */
const clipUrls = new Map<string, { url: Promise<string>; users: number }>();

function acquireClipUrl(artifactId: string): Promise<string> {
  let entry = clipUrls.get(artifactId);
  if (!entry) {
    entry = { url: fetchVideoOutputBlobUrl(artifactId), users: 0 };
    clipUrls.set(artifactId, entry);
    // A failed fetch is forgotten, so the next player tries again.
    entry.url.catch(() => clipUrls.get(artifactId) === entry && clipUrls.delete(artifactId));
  }
  entry.users += 1;
  return entry.url;
}

function releaseClipUrl(artifactId: string): void {
  const entry = clipUrls.get(artifactId);
  if (!entry) return;
  entry.users -= 1;
  // Freed a moment later, so a player that goes and comes straight back (picking the clip, a remount) reuses it.
  setTimeout(() => {
    if (entry.users > 0 || clipUrls.get(artifactId) !== entry) return;
    clipUrls.delete(artifactId);
    entry.url.then((url) => URL.revokeObjectURL(url)).catch(() => undefined);
  }, 1000);
}

/**
 * A saved clip as an object URL. The file route needs the API token, which a plain
 * `<video src>` cannot send, so the file is fetched and handed over as a blob.
 */
function useClipUrl(artifactId: string | null): { url: string | null; failed: boolean } {
  const [state, setState] = useState<{ id: string | null; url: string | null; failed: boolean }>({ id: null, url: null, failed: false });
  useEffect(() => {
    if (!artifactId) return undefined;
    let cancelled = false;
    acquireClipUrl(artifactId)
      .then((url) => {
        if (!cancelled) setState({ id: artifactId, url, failed: false });
      })
      .catch(() => {
        if (!cancelled) setState({ id: artifactId, url: null, failed: true });
      });
    return () => {
      cancelled = true;
      releaseClipUrl(artifactId);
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

/** A strip thumbnail: the poster frame, or the clip itself where no poster can be made (no ffmpeg). */
function Thumb({ artifact }: { artifact: VideoOutputArtifact }) {
  const poster = useVideoPoster(artifact.artifactId);
  if (poster.url) return <img src={poster.url} alt="" />;
  if (poster.failed) return <Clip artifact={artifact} thumb />;
  return <span className="video-studio__thumb-wait" aria-hidden="true" />;
}

export function VideoStudioResult({ p, hasModels }: { p: VideoStudioTabProps; hasModels: boolean }) {
  const { t } = useTranslation("studio");
  const recent = (p.videoOutputs ?? []).slice(0, RECENT_CLIPS);
  const latestId = recent[0]?.artifactId ?? null;
  const [picked, setPicked] = useState<string | null>(null);
  // A clip that has just been saved takes the stage.
  useEffect(() => setPicked(null), [latestId]);
  const shown = recent.find((artifact) => artifact.artifactId === picked) ?? recent[0] ?? null;

  // A clip's settings belong to the model that made it: Use settings switches to that model first,
  // and says so instead when the model is not installed.
  const [missingModel, setMissingModel] = useState<string | null>(null);
  const [pending, setPending] = useState<VideoOutputArtifact | null>(null);
  useEffect(() => setMissingModel(null), [shown?.artifactId, p.selectedVideoVariant?.id]);

  function apply(artifact: VideoOutputArtifact) {
    p.onVideoPromptChange(artifact.prompt);
    p.onVideoWidthChange(artifact.width);
    p.onVideoHeightChange(artifact.height);
    p.onVideoNumFramesChange(artifact.numFrames);
    p.onVideoFpsChange(artifact.fps);
    p.onVideoUseRandomSeedChange(false);
    p.onVideoSeedInputChange(String(artifact.seed));
    p.onVideoStepsChange(artifact.steps);
    p.onVideoGuidanceChange(artifact.guidance);
    if (typeof artifact.negativePrompt === "string") p.onVideoNegativePromptChange(artifact.negativePrompt);
  }

  function useSettings(artifact: VideoOutputArtifact) {
    if (artifact.modelId === p.selectedVideoVariant?.id) return apply(artifact);
    const maker = p.videoCatalog.flatMap((family) => family.variants).find((variant) => variant.id === artifact.modelId);
    if (!maker?.availableLocally) return setMissingModel(artifact.modelName);
    setPending(artifact);
    p.onSelectedVideoModelIdChange(maker.id);
  }

  // Choosing a model puts that model's defaults in the form, so the clip's settings go in after them.
  const selectedId = p.selectedVideoVariant?.id;
  useEffect(() => {
    if (!pending || pending.modelId !== selectedId) return undefined;
    const timer = setTimeout(() => {
      apply(pending);
      setPending(null);
    }, 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending, selectedId]);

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
      status={
        missingModel ? (
          <p className="muted-text video-studio__result-note" role="status">
            {t("videoStudio.result.modelNotInstalled", {
              defaultValue: "{name} made this clip and is not installed, so its settings were not applied.",
              name: missingModel,
            })}
          </p>
        ) : undefined
      }
      recent={recent.map((artifact) => ({ id: artifact.artifactId, label: artifact.prompt, thumb: <Thumb artifact={artifact} /> }))}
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
