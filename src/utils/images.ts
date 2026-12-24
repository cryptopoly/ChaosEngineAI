import type { ImageModelFamily, ImageModelVariant, ImageOutputArtifact } from "../types";
import type { ImageGalleryOrientationFilter } from "../types/image";
import { mediaDownloadGb } from "./format";
import { openingModel } from "./openingModel";

export * from "./imageMemory";

export function flattenImageVariants(families: ImageModelFamily[]): ImageModelVariant[] {
  return families.flatMap((family) => family.variants);
}

export function defaultImageVariantForFamily(family?: ImageModelFamily | null): ImageModelVariant | null {
  if (!family) return null;
  return family.variants.find((variant) => variant.id === family.defaultVariantId) ?? family.variants[0] ?? null;
}

/** FU-478: true when the row's engine is known to be missing here: the backend's mark (M1), or a Nunchaku row
 * while the Nunchaku package is not installed. ``nunchakuAvailable`` is ``null`` until the backend has said, which
 * counts as not missing. */
export function imageVariantEngineMissing(
  variant: Pick<ImageModelVariant, "nunchakuRepo" | "engineMissing">,
  nunchakuAvailable: boolean | null,
): boolean {
  return Boolean(variant.engineMissing) || (Boolean(variant.nunchakuRepo) && nunchakuAvailable === false);
}

/**
 * The size a run is made at with Preview on, as the backend works it out: 512 px on the long edge, then raised to
 * the model's smallest side (``_apply_draft_resolution`` and ``_apply_min_side`` in media_artifacts.py).
 */
export function previewSize(width: number, height: number, minSide?: number | null): { width: number; height: number } {
  const scale = 512 / Math.max(width, height);
  const drafted = (side: number) => (scale >= 1 ? side : Math.max(256, Math.floor(Math.round(side * scale) / 8) * 8));
  const size = { width: drafted(width), height: drafted(height) };
  const raise = (minSide ?? 0) / Math.min(size.width, size.height);
  if (raise <= 1) return size;
  const raised = (side: number) => Math.round((side * raise) / 16) * 16;
  return { width: raised(size.width), height: raised(size.height) };
}

/** Whether pictures can be made with this row now: it is installed and what it runs on is here. The one place that says so. */
export function imageVariantUsable(variant: ImageModelVariant | null | undefined, nunchakuAvailable: boolean | null): boolean {
  return variant?.availableLocally === true && !imageVariantEngineMissing(variant, nunchakuAvailable);
}

/** The row Image Studio opens on (see ``openingModel``), else the first family's default. */
export function defaultImageVariantFor(
  families: ImageModelFamily[],
  nunchakuAvailable: boolean | null,
): ImageModelVariant | null {
  return (
    openingModel(
      flattenImageVariants(families),
      ["pictures", "pictures-look"],
      (variant) => imageVariantUsable(variant, nunchakuAvailable),
    ) ?? defaultImageVariantForFamily(families[0])
  );
}

export function findImageVariantById(families: ImageModelFamily[], variantId: string): ImageModelVariant | null {
  for (const family of families) {
    const match = family.variants.find((variant) => variant.id === variantId);
    if (match) return match;
  }
  return null;
}

export function findImageVariantByRepo(families: ImageModelFamily[], repo: string | null | undefined): ImageModelVariant | null {
  if (!repo) return null;
  for (const family of families) {
    const match = family.variants.find((variant) => variant.repo === repo);
    if (match) return match;
  }
  return null;
}

/** The repo a variant's download, pause and delete go to: a Nunchaku row downloads under its pack
 * (the backend brings the base repo's text encoders and VAE with it), every other row under its repo. */
export function imageDownloadRepo(variant: Pick<ImageModelVariant, "repo" | "nunchakuRepo">): string {
  return variant.nunchakuRepo || variant.repo;
}

/** The one file a row downloads where its repo holds other rows' files too. Null for a row whose download is its repo. */
export function imageDownloadFile(variant: Pick<ImageModelVariant, "ownFile">): string | null {
  return variant.ownFile ?? null;
}

/** Every engine but the stand-in makes real pictures. */
export function imageRuntimeKind(label?: string | null): "placeholder" | "real" {
  return (label ?? "").toLowerCase().includes("placeholder") ? "placeholder" : "real";
}

/** Two engines write a line about themselves on each picture they make; with nothing more it is no note (IMG-15). */
const ENGINE_LINE = /^(Generated via sd\.cpp subprocess \([^)]*\)\.|MLX native \([^)]*\)(, peak [\d.]+ GB)?(, model kept loaded)?)$/;

export function hasImageNote(note?: string | null): boolean {
  return Boolean(note) && !ENGINE_LINE.test(note!.trim());
}

export function imageOrientation(width: number, height: number): Exclude<ImageGalleryOrientationFilter, "all"> {
  if (width === height) return "square";
  return width > height ? "landscape" : "portrait";
}

export function imageArtifactTimestamp(artifact: ImageOutputArtifact) {
  const timestamp = Date.parse(artifact.createdAt);
  return Number.isNaN(timestamp) ? 0 : timestamp;
}

export function imageDiscoverVariantHaystack(variant: ImageModelVariant) {
  return [
    variant.name,
    variant.familyName ?? "",
    variant.provider,
    variant.repo,
    variant.runtime,
    variant.recommendedResolution,
    variant.note,
    variant.updatedLabel ?? "",
    variant.license ?? "",
    variant.pipelineTag ?? "",
    variant.downloadsLabel ?? "",
    variant.likesLabel ?? "",
    String(mediaDownloadGb(variant)),
    String(variant.repoSizeGb ?? ""),
    String(variant.coreWeightsGb ?? ""),
    variant.gated ? "gated access" : "open access",
    variant.taskSupport.join(" "),
    variant.styleTags.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function imageDiscoverFamilyHaystack(family: ImageModelFamily) {
  return [
    family.name,
    family.provider,
    family.headline,
    family.summary,
    family.updatedLabel,
    family.badges.join(" "),
    ...family.variants.map((variant) => imageDiscoverVariantHaystack(variant)),
  ]
    .join(" ")
    .toLowerCase();
}

export function imageDiscoverVariantMatchesQuery(variant: ImageModelVariant, query: string) {
  if (!query) return true;
  return imageDiscoverVariantHaystack(variant).includes(query);
}

export function imageDiscoverFamilyMatchesQuery(family: ImageModelFamily, query: string) {
  if (!query) return true;
  return imageDiscoverFamilyHaystack(family).includes(query);
}
