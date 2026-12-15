/**
 * What the shot editor's Import footage offers (review 2026-12-15, item 6): this project's own takes first (the
 * other shots' stills and clips), then gallery files made for this project that no shot holds any more, then the
 * rest of the galleries (other projects and the studios) behind a disclosure. No React here, so it is unit-tested.
 */
import type { ImageOutputArtifact, StoryboardProject, VideoOutputArtifact } from "../../types";

export interface ProjectTakeChoice {
  key: string;
  /** Project-relative files; the backend copies them into this shot as a new take. */
  still: string | null;
  clip: string | null;
  shotNumber: number;
  takeNumber: number;
}

/** Every take of the other shots with a still or a clip, shot by shot, each shot's take in use first. */
export function projectTakeChoices(project: Pick<StoryboardProject, "shots">, shotId: string): ProjectTakeChoice[] {
  const out: ProjectTakeChoice[] = [];
  project.shots.forEach((shot, index) => {
    if (shot.id === shotId) return;
    const rows = shot.takes
      .map((take, takeIndex) => ({ take, takeIndex }))
      .filter(({ take }) => Boolean(take.still || take.clip));
    rows.sort((a, b) => Number(b.take.id === shot.activeTake) - Number(a.take.id === shot.activeTake));
    for (const { take, takeIndex } of rows) {
      out.push({ key: `${shot.id}:${take.id}`, still: take.still, clip: take.clip, shotNumber: index + 1, takeNumber: takeIndex + 1 });
    }
  });
  return out;
}

export interface GallerySplit<T> {
  /** Made for this project, by a shot it no longer has (its other files are already among the takes). */
  project: T[];
  /** Everything else: other projects and the studios, newest first as the gallery keeps them. */
  other: T[];
}

/** A gallery split into this project's files and the rest; files with no path are left out. */
export function splitGallery<T extends ImageOutputArtifact | VideoOutputArtifact>(
  gallery: readonly T[],
  project: Pick<StoryboardProject, "id" | "shots">,
  path: (item: T) => string | null | undefined,
): GallerySplit<T> {
  const shots = new Set(project.shots.map((shot) => shot.id));
  const split: GallerySplit<T> = { project: [], other: [] };
  for (const item of gallery) {
    if (!path(item)) continue;
    if (item.projectId !== project.id) split.other.push(item);
    else if (!item.shotId || !shots.has(item.shotId)) split.project.push(item);
  }
  return split;
}
