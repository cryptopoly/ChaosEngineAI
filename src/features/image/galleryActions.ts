/**
 * Image gallery / artifact-driven action helpers.
 *
 * Helpers pulled out of ``useImageState`` so the hook can stay
 * focused on selection + generation lifecycle. Each takes the setters /
 * callbacks it actually mutates as a deps object:
 *
 * * ``hydrateFormFromArtifact`` — push every field from a saved artifact
 *   (model, prompt, dimensions, steps/guidance, seed, ratio + quality
 *   preset matches) back into the Studio form, then optionally jump to
 *   the Image Studio tab. ``randomizeSeed`` flips the form to "random
 *   each run" and clears the seed input — the entry-point for "Vary
 *   seed". Its reference pictures replace the form's (none clears them);
 *   the promise gives them, or null when one is no longer on disk. When
 *   the model that made it cannot be used here the form is left alone and
 *   the page says so: another model would make another picture.
 * * ``withNewOutputs`` — the gallery's list with just-made pictures first:
 *   a run answers with its own pictures only, never the whole list.
 * * ``deleteArtifact`` — DELETE the saved output, prune the in-flight
 *   modal's artifact list, and shift the selected artifact id forward.
 *   When the modal becomes empty + idle the modal closes.
 * * ``varyImageSeed`` — full "Vary seed" flow: hydrates the form (with
 *   randomize=true), then submits a fresh generation with the artifact's
 *   knobs, its reference pictures and a random seed; no run starts when
 *   one of those, or the model, is gone. Picks the matching quality preset off the
 *   artifact's steps + guidance to keep the dropdown honest.
 * * ``useSameImageSettings`` — load every form field from an artifact
 *   without submitting. Optionally closes the generation modal so the
 *   user lands back in the Studio with a pre-filled form.
 *
 * Extracted from ``src/hooks/useImageState.ts`` as part of the v0.8.0
 * Phase 2c-5 refactor.
 */

import type { Dispatch, SetStateAction } from "react";
import i18next from "i18next";
import { deleteImageOutput, getImageMissingPictures } from "../../api";
import type { InputImage } from "../../components/InputImagePicker";
import { IMAGE_QUALITY_PRESETS, IMAGE_RATIO_PRESETS } from "../../constants";
import type {
  ImageOutputArtifact,
  ImageQualityPreset,
} from "../../types";
import { savedPictures } from "./savedPictures";

type RatioPresetId = (typeof IMAGE_RATIO_PRESETS)[number]["id"];

interface HydrateDeps {
  /** The model that made the picture can be used here now (``imageVariantUsable``). */
  makerUsable: boolean;
  setSelectedImageModelId: (id: string) => void;
  setImagePrompt: (text: string) => void;
  setImageNegativePrompt: (text: string) => void;
  setImageWidth: (px: number) => void;
  setImageHeight: (px: number) => void;
  setImageSteps: (steps: number) => void;
  setImageGuidance: (guidance: number) => void;
  setImageBatchSize: (size: number) => void;
  setImageRatioId: (id: RatioPresetId) => void;
  setImageQualityPreset: (id: ImageQualityPreset) => void;
  setImageUseRandomSeed: (random: boolean) => void;
  setImageSeedInput: (text: string) => void;
  openImageStudio: (modelId?: string) => void;
  imageOutputs: ImageOutputArtifact[];
  setImageReferences: (images: InputImage[]) => void;
  setImageReferenceStrength: (strength: number) => void;
  setError: (msg: string | null) => void;
}

let latestReuse = 0;

export async function hydrateFormFromArtifact(
  artifact: ImageOutputArtifact,
  randomizeSeed: boolean,
  deps: HydrateDeps,
): Promise<InputImage[] | null> {
  if (!deps.makerUsable) {
    deps.setError(
      i18next.t("studio:savedPictures.modelNotUsable", {
        name: artifact.modelName,
        defaultValue: "{name}, which made this picture, is not installed or cannot run here, so its settings were not applied.",
      }),
    );
    return null;
  }
  deps.setSelectedImageModelId(artifact.modelId);
  deps.setImagePrompt(artifact.prompt);
  deps.setImageNegativePrompt(artifact.negativePrompt ?? "");
  deps.setImageWidth(artifact.width);
  deps.setImageHeight(artifact.height);
  deps.setImageSteps(artifact.steps);
  deps.setImageGuidance(artifact.guidance);
  deps.setImageBatchSize(1);
  const ratioPreset = IMAGE_RATIO_PRESETS.find(
    (preset) => preset.width === artifact.width && preset.height === artifact.height,
  );
  if (ratioPreset) deps.setImageRatioId(ratioPreset.id);
  const qualityPreset = IMAGE_QUALITY_PRESETS.find(
    (preset) => preset.steps === artifact.steps && preset.guidance === artifact.guidance,
  );
  if (qualityPreset) deps.setImageQualityPreset(qualityPreset.id);
  deps.setImageUseRandomSeed(randomizeSeed);
  deps.setImageSeedInput(randomizeSeed ? "" : String(artifact.seed));
  deps.setImageReferences([]);
  if (typeof artifact.imageStrength === "number") deps.setImageReferenceStrength(artifact.imageStrength);
  deps.openImageStudio(artifact.modelId);
  const mine = ++latestReuse;
  const { images, gone } = await savedPictures(
    artifact.referenceImagePaths ?? [], deps.imageOutputs, () => getImageMissingPictures(artifact.artifactId),
  );
  // Another picture's settings were asked for meanwhile: the form is that one's now.
  if (mine !== latestReuse) return gone.length === 0 ? images : null;
  deps.setImageReferences(images);
  if (gone.length === 0) return images;
  const names = gone.join(", ");
  deps.setError(
    randomizeSeed
      ? i18next.t("studio:savedPictures.goneNoVariation", {
          names,
          defaultValue: "No new picture was made: this one used {names}, which can no longer be found on this computer. The other settings are in the form.",
        })
      : i18next.t("studio:savedPictures.gone", {
          names,
          defaultValue: "Made with {names}, which can no longer be found on this computer. The other settings are in the form, but the result will look different.",
        }),
  );
  return null;
}

/** ``current`` with the pictures a run just made in front. */
export function withNewOutputs(made: ImageOutputArtifact[], current: ImageOutputArtifact[]): ImageOutputArtifact[] {
  const ids = new Set(made.map((artifact) => artifact.artifactId));
  return [...made, ...current.filter((artifact) => !ids.has(artifact.artifactId))];
}

interface DeleteArtifactDeps {
  imageGenerationArtifacts: ImageOutputArtifact[];
  showImageGenerationModal: boolean;
  imageBusy: boolean;
  setImageOutputs: Dispatch<SetStateAction<ImageOutputArtifact[]>>;
  setImageGenerationArtifacts: (artifacts: ImageOutputArtifact[]) => void;
  setSelectedImageGenerationArtifactId: Dispatch<SetStateAction<string | null>>;
  setShowImageGenerationModal: (open: boolean) => void;
  setError: (msg: string | null) => void;
}

export async function deleteArtifact(
  artifactId: string,
  deps: DeleteArtifactDeps,
): Promise<void> {
  try {
    await deleteImageOutput(artifactId);
    // One entry, as the backend deletes one: a copied outputs folder shows the same id twice.
    deps.setImageOutputs((current) => {
      const at = current.findIndex((artifact) => artifact.artifactId === artifactId);
      return current.filter((_, index) => index !== at);
    });
    const nextArtifacts = deps.imageGenerationArtifacts.filter(
      (artifact) => artifact.artifactId !== artifactId,
    );
    deps.setImageGenerationArtifacts(nextArtifacts);
    deps.setSelectedImageGenerationArtifactId((current) => {
      if (current && nextArtifacts.some((artifact) => artifact.artifactId === current)) return current;
      return nextArtifacts[0]?.artifactId ?? null;
    });
    if (deps.showImageGenerationModal && nextArtifacts.length === 0 && !deps.imageBusy) {
      deps.setShowImageGenerationModal(false);
    }
  } catch (err) {
    deps.setError(err instanceof Error ? err.message : "Could not delete image output.");
  }
}

interface SubmitOverrides {
  modelId?: string;
  prompt?: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  guidance?: number;
  batchSize?: number;
  qualityPreset?: ImageQualityPreset;
  seed?: number | null;
  referenceImages?: InputImage[];
  imageStrength?: number;
}

interface VarySeedDeps {
  imageQualityPreset: ImageQualityPreset;
  hydrateFormFromArtifact: (artifact: ImageOutputArtifact, randomizeSeed: boolean) => Promise<InputImage[] | null>;
  setShowImageGenerationModal: (open: boolean) => void;
  submitImageGeneration: (overrides?: SubmitOverrides) => Promise<void>;
}

export async function varyImageSeed(
  artifact: ImageOutputArtifact,
  deps: VarySeedDeps,
): Promise<void> {
  const matchedQualityPreset =
    IMAGE_QUALITY_PRESETS.find(
      (preset) => preset.steps === artifact.steps && preset.guidance === artifact.guidance,
    )?.id ?? deps.imageQualityPreset;
  const referenceImages = await deps.hydrateFormFromArtifact(artifact, true);
  if (referenceImages === null) return deps.setShowImageGenerationModal(false); // the page says what is gone
  await deps.submitImageGeneration({
    modelId: artifact.modelId,
    prompt: artifact.prompt,
    negativePrompt: artifact.negativePrompt ?? "",
    width: artifact.width,
    height: artifact.height,
    steps: artifact.steps,
    guidance: artifact.guidance,
    batchSize: 1,
    qualityPreset: matchedQualityPreset,
    seed: Math.floor(Math.random() * 2147483647),
    // Always sent, so a picture left in the form is not used for a result that was made without one.
    referenceImages,
    imageStrength: artifact.imageStrength ?? undefined,
  });
}

interface UseSameSettingsDeps {
  hydrateFormFromArtifact: (artifact: ImageOutputArtifact) => Promise<InputImage[] | null>;
  setShowImageGenerationModal: (open: boolean) => void;
}

export function useSameImageSettings(
  artifact: ImageOutputArtifact,
  closeModal: boolean,
  deps: UseSameSettingsDeps,
): void {
  void deps.hydrateFormFromArtifact(artifact);
  if (closeModal) deps.setShowImageGenerationModal(false);
}
