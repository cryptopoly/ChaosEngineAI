/** Image upscaling: what can be upscaled, the sizes it can be made, and why a size is off. */
import type { ImageOutputArtifact } from "../../types";

export const UPSCALE_SCALES = [2, 4] as const;

/** The picture the Upscale dialog works on: a saved one, or a file picked from disk (size unknown until it runs). */
export interface ImageUpscaleSource {
  path: string;
  name: string;
  artifactId?: string;
  previewUrl?: string;
  width?: number;
  height?: number;
}

/** A saved picture with a real file (a placeholder drawing has none to upscale). */
export function canUpscale(artifact: Pick<ImageOutputArtifact, "imagePath">): boolean {
  return /\.(png|jpe?g|webp)$/i.test(artifact.imagePath ?? "");
}

export function upscaleSourceOf(artifact: ImageOutputArtifact): ImageUpscaleSource {
  const path = artifact.imagePath ?? "";
  return {
    path,
    name: path.split(/[\\/]/).pop() || path,
    artifactId: artifact.artifactId,
    previewUrl: artifact.previewUrl,
    width: artifact.width,
    height: artifact.height,
  };
}

/** The size the result will have, or null while the source's size is not known. */
export function upscaledSize(source: ImageUpscaleSource | null, scale: number): { width: number; height: number } | null {
  if (!source?.width || !source.height) return null;
  return { width: source.width * scale, height: source.height * scale };
}

export function tooLargeFor(
  source: ImageUpscaleSource | null,
  scale: number,
  limit: { maxOutputPixels: number; maxOutputSide: number },
): boolean {
  const size = upscaledSize(source, scale);
  if (!size) return false;
  return size.width * size.height > limit.maxOutputPixels || Math.max(size.width, size.height) > limit.maxOutputSide;
}
