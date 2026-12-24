/**
 * The Video Studio's result area (D0173): the latest saved clip beside the form, with Use settings,
 * Upscale and a menu, then the few clips before it and a way into the gallery. The clips are the
 * Video gallery's own list, so a clip made here shows as soon as it is saved. A clip whose settings
 * were asked for in the gallery takes the stage too.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoOutputBlobUrl, getVideoMissingPictures } from "../../api";
import type { ActionMenuItem } from "../../components/ActionMenu";
import { HiddenRunPlace } from "../../components/HiddenRun";
import { StudioResultArea } from "../../components/studio/StudioResultArea";
import { summaryLine } from "../../components/studioSummary";
import { useReducedMotion } from "../../hooks/useReducedMotion";
import type { VideoOutputArtifact } from "../../types";
import { number } from "../../utils";
import { savedPictures } from "../image/savedPictures";
import { requestUpscale } from "../videoupscale/upscaleSource";
import { EMPTY_LIP_SYNC, lipSyncOfClip } from "./lipSyncLogic";
import { clearClipSettings, installedMaker, makerMissingText, peekClipSettings } from "./reuseClip";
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
  const reducedMotion = useReducedMotion();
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
    <video src={url} controls loop muted playsInline autoPlay={!reducedMotion} preload="metadata" data-testid="video-studio-latest" />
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
  const clips = p.videoOutputs ?? [];
  const recent = clips.slice(0, RECENT_CLIPS);
  const latestId = recent[0]?.artifactId ?? null;
  const [picked, setPicked] = useState<string | null>(null);
  // A clip that has just been saved takes the stage.
  const newest = useRef(latestId);
  useEffect(() => {
    if (newest.current !== latestId) setPicked(null);
    newest.current = latestId;
  }, [latestId]);
  const shown = clips.find((artifact) => artifact.artifactId === picked) ?? recent[0] ?? null;

  // A clip's settings belong to the model that made it: Use settings switches to that model first,
  // and says so instead when the model is not installed.
  const [note, setNote] = useState<string | null>(null);
  const [pending, setPending] = useState<VideoOutputArtifact | null>(null);
  useEffect(() => setNote(null), [shown?.artifactId, p.selectedVideoVariant?.id]);

  const applied = useRef(0);
  async function apply(artifact: VideoOutputArtifact) {
    const mine = ++applied.current;
    p.onVideoPromptChange(artifact.prompt);
    p.onVideoWidthChange(artifact.width);
    p.onVideoHeightChange(artifact.height);
    p.onVideoNumFramesChange(artifact.numFrames);
    p.onVideoFpsChange(artifact.fps);
    p.onVideoUseRandomSeedChange(false);
    p.onVideoSeedInputChange(String(artifact.seed));
    p.onVideoStepsChange(artifact.steps);
    p.onVideoGuidanceChange(artifact.guidance);
    p.onVideoNegativePromptChange(artifact.negativePrompt ?? "");
    // Its start and end pictures and its vocal, in place of any the form still holds (M6, VID-07).
    p.onVideoStartImageChange(null);
    p.onVideoEndImageChange(null);
    p.onVideoLipSyncChange?.(EMPTY_LIP_SYNC);
    const { startImagePath, endImagePath, audioPath } = artifact;
    const { images, gone } = await savedPictures(
      [startImagePath, endImagePath, audioPath], p.imageGallery, () => getVideoMissingPictures(artifact.artifactId),
    );
    if (mine !== applied.current) return; // another clip's settings were asked for meanwhile
    p.onVideoStartImageChange(images.find((image) => image.path === startImagePath) ?? null);
    p.onVideoEndImageChange(images.find((image) => image.path === endImagePath) ?? null);
    const vocalThere = images.some((file) => file.path === audioPath);
    if (vocalThere) p.onVideoLipSyncChange?.(lipSyncOfClip(artifact));
    const notes: string[] = [];
    if (gone.length > 0) {
      notes.push(
        t("savedPictures.gone", {
          names: gone.join(", "),
          defaultValue: "Made with {names}, which can no longer be found on this computer. The other settings are in the form, but the result will look different.",
        }),
      );
    }
    if (vocalThere && artifact.audioStartSeconds == null) {
      notes.push(
        t("clipsPage.oldVocal", {
          defaultValue: "This clip was saved before the app kept where in the vocal it starts and whether the vocal is sung. Check both before you generate.",
        }),
      );
    }
    setNote(notes.join(" ") || null);
  }

  function useSettings(artifact: VideoOutputArtifact) {
    if (artifact.modelId === p.selectedVideoVariant?.id) return void apply(artifact);
    const maker = installedMaker(p.videoCatalog, artifact);
    if (!maker) return setNote(makerMissingText(p.videoCatalog, artifact));
    setPending(artifact);
    p.onSelectedVideoModelIdChange(maker.id);
  }

  // A clip sent here from the gallery: it was opened with that clip's model, whose defaults go in first.
  useEffect(() => {
    const sent = peekClipSettings();
    if (!sent) return;
    clearClipSettings();
    setPicked(sent.artifactId);
    setPending(sent);
  }, []);

  // Choosing a model puts that model's defaults in the form, so the clip's settings go in after them.
  const selectedId = p.selectedVideoVariant?.id;
  useEffect(() => {
    if (!pending || pending.modelId !== selectedId) return undefined;
    const timer = setTimeout(() => {
      void apply(pending);
      setPending(null);
    }, 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending, selectedId]);

  const path = shown?.videoPath ?? null;
  const menu: ActionMenuItem[] =
    shown && path && p.onRevealPath
      ? [{ id: "reveal", label: t("videoGallery.card.revealFile", { defaultValue: "Reveal file" }), onSelect: () => p.onRevealPath?.(path) }]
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
                // Before the list of models is there, its maker would be said not to be installed.
                disabled: p.videoBusy || p.catalogLoading,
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
        <>
          <HiddenRunPlace kind="video" />
          {note ? <p className="muted-text video-studio__result-note" role="status">{note}</p> : null}
        </>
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
