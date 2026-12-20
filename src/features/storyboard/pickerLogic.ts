/**
 * Pure rules for the Cast picture picker (D-65): what each source offers (the Image gallery, this project's
 * shot stills), which dropped or pasted files are pictures, and the four-picture limit. No React here so the
 * rules are unit-tested directly.
 */
import type { ImageOutputArtifact, StoryboardProject, StoryboardReference } from "../../types";
import { castOutOf } from "./castLock";
import { takePlaces } from "./variations/variationsLogic";

/** Pictures per character or place (front, side, detail...). Mirrors MAX_REF_IMAGES in models.py. */
export const MAX_PICTURES = 4;
/** Gallery and still grids show this many at a time; "Show more" adds as many again. */
export const PICKER_GRID_LIMIT = 24;

export type PictureSource = "file" | "gallery" | "shot" | "path";

export const PICTURE_MIME = ["image/png", "image/jpeg", "image/webp"] as const;
const PICTURE_EXT = /\.(png|jpe?g|webp)$/i;

export function canAddPicture(reference: Pick<StoryboardReference, "images">): boolean {
  return reference.images.length < MAX_PICTURES;
}

/** True for a file the picker takes: a PNG, JPEG or WebP by type, or by name when the type is empty. */
export function isPictureFile(file: Pick<File, "type" | "name">): boolean {
  if (file.type) return (PICTURE_MIME as readonly string[]).includes(file.type);
  return PICTURE_EXT.test(file.name);
}

/** The pictures in a drop or a paste, in order, at most `room` of them. */
export function picturesFrom(files: ArrayLike<File> | null | undefined, room: number): File[] {
  if (!files || room <= 0) return [];
  return Array.from(files).filter(isPictureFile).slice(0, room);
}

export interface GalleryChoice {
  id: string;
  path: string;
  previewUrl: string;
  label: string;
}

/**
 * Saved images the picker can use, newest first as the gallery keeps them. Images made for this project come
 * first; the query matches the prompt and the model name.
 */
export function galleryChoices(
  gallery: readonly ImageOutputArtifact[],
  query: string,
  projectId: string | null,
  limit = PICKER_GRID_LIMIT,
): GalleryChoice[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const usable = gallery.filter((item) => item.imagePath && item.previewUrl);
  const matching = usable.filter((item) => {
    const text = `${item.prompt ?? ""} ${item.modelName ?? ""}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  const mine = projectId ? matching.filter((item) => item.projectId === projectId) : [];
  const rest = matching.filter((item) => !mine.includes(item));
  return [...mine, ...rest].slice(0, limit).map((item) => ({
    id: item.artifactId,
    path: item.imagePath as string,
    previewUrl: item.previewUrl,
    label: item.prompt || item.modelName || item.artifactId,
  }));
}

export interface ShotStillChoice {
  key: string;
  /** The project-relative still; the backend copies it into the cast folder. */
  path: string;
  shotNumber: number;
  /** The picture's number as the Variations panel numbers it ("Picture 2"). */
  pictureNumber: number;
  active: boolean;
  takeId: string;
}

/** Every picture of this project's takes, once each, shot by shot, the active take's first. */
export function shotStillChoices(project: Pick<StoryboardProject, "shots">, limit = PICKER_GRID_LIMIT): ShotStillChoice[] {
  const choices: ShotStillChoice[] = [];
  project.shots.forEach((shot, index) => {
    const places = takePlaces(shot);
    const rows = shot.takes.filter((take) => Boolean(take.still));
    rows.sort((a, b) => Number(b.id === shot.activeTake) - Number(a.id === shot.activeTake));
    const seen = new Set<number>();
    for (const take of rows) {
      // Takes that share one picture (its clips) show it once.
      const picture = places.get(take.id)?.picture ?? 0;
      if (seen.has(picture)) continue;
      seen.add(picture);
      choices.push({
        key: `${shot.id}:${take.id}`,
        path: take.still as string,
        shotNumber: index + 1,
        pictureNumber: picture,
        active: take.id === shot.activeTake,
        takeId: take.id,
      });
    }
  });
  return choices.slice(0, limit);
}
