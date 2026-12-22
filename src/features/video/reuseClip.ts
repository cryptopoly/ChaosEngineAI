/**
 * "Use same settings" on a Video Gallery clip (M12): the gallery leaves the clip here and opens the Studio, whose
 * result area takes it when it mounts and puts its settings in the form. The same hand-off as `upscaleSource`.
 */
import type { VideoModelFamily, VideoModelVariant, VideoOutputArtifact } from "../../types";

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

/** The model that made a clip, or null when it is not on this computer any more. */
export function installedMaker(catalog: VideoModelFamily[], clip: VideoOutputArtifact): VideoModelVariant | null {
  const maker = catalog.flatMap((family) => family.variants).find((variant) => variant.id === clip.modelId);
  return maker?.availableLocally ? maker : null;
}
