/**
 * The pictures a saved result was made from, put back in the form by "Use same settings" and "Vary seed" (M6), in
 * both Studios. A picture that has since been moved or deleted is left out and named, never dropped in silence.
 */
import { fileNameOf, type InputImage } from "../../components/InputImagePicker";
import type { ImageOutputArtifact } from "../../types";

export interface SavedPictures {
  /** In the order they were given, without the ones that are gone. */
  images: InputImage[];
  /** File names of the ones that are gone. */
  gone: string[];
}

/** `readMissing` asks the backend which of the result's own pictures are no longer there; it is not asked for a
 * result made without one. If it cannot answer, the pictures go in the form and the run itself checks them. */
export async function savedPictures(
  paths: readonly (string | null | undefined)[],
  gallery: readonly ImageOutputArtifact[],
  readMissing: () => Promise<string[]>,
): Promise<SavedPictures> {
  const saved = paths.filter((path): path is string => Boolean(path));
  if (saved.length === 0) return { images: [], gone: [] };
  const missing = await readMissing().catch(() => [] as string[]);
  return {
    images: saved
      .filter((path) => !missing.includes(path))
      .map((path) => ({ path, name: fileNameOf(path), previewUrl: gallery.find((item) => item.imagePath === path)?.previewUrl })),
    gone: saved.filter((path) => missing.includes(path)).map(fileNameOf),
  };
}
