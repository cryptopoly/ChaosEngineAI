/**
 * "Use same settings" on a Video Gallery clip (M12): the gallery leaves the clip here and opens the Studio, whose
 * result area takes it when it mounts and puts its settings in the form. The same hand-off as `upscaleSource`.
 */
import type { VideoModelFamily, VideoModelVariant, VideoOutputArtifact } from "../../types";
import { makerUnusableText } from "../../components/studio/engineText";
import { findVideoVariantById, videoVariantUsable } from "../../utils/videos";

let waiting: VideoOutputArtifact | null = null;

export function requestClipSettings(clip: VideoOutputArtifact): void {
  waiting = clip;
}

export function peekClipSettings(): VideoOutputArtifact | null {
  return waiting;
}

export function clearClipSettings(): void {
  waiting = null;
}

/** The model that made a clip, or null when it cannot be used here now: not installed any more, or without its engine. */
export function installedMaker(catalog: VideoModelFamily[], clip: VideoOutputArtifact): VideoModelVariant | null {
  const maker = findVideoVariantById(catalog, clip.modelId);
  return videoVariantUsable(maker) ? maker : null;
}

/** What to say when ``installedMaker`` finds none: why, and what to do about it. */
export function makerMissingText(catalog: VideoModelFamily[], clip: VideoOutputArtifact): string {
  return makerUnusableText("clip", clip.modelName, findVideoVariantById(catalog, clip.modelId));
}
