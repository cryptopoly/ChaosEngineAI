/**
 * Image Studio, "More options": negative prompt, start image strength, exact width and height, number of
 * images, seed, and the sizes left off the first row because this computer is short of memory for them.
 * The fields moved out of ImageStudioTab unchanged.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { clampStudioSide } from "../../components/recommendedSettings";
import type { InputImage } from "../../components/InputImagePicker";
import type { ImageModelVariant } from "../../types";

export interface ImageStudioMoreOptionsProps {
  selectedImageVariant: ImageModelVariant | null;
  imageBusy: boolean;
  imageNegativePrompt: string;
  onImageNegativePromptChange: (value: string) => void;
  imageReferences: InputImage[];
  imageReferenceStrength: number;
  onImageReferenceStrengthChange: (next: number) => void;
  imageMinSide: number;
  imageMaxSide: number;
  imageWidth: number;
  onImageWidthChange: (value: number) => void;
  imageHeight: number;
  onImageHeightChange: (value: number) => void;
  imageBatchSize: number;
  onImageBatchSizeChange: (value: number) => void;
  imageUseRandomSeed: boolean;
  onImageUseRandomSeedChange: (value: boolean) => void;
  imageSeedInput: string;
  onImageSeedInputChange: (value: string) => void;
  /** The larger size presets, when the first row leaves some out. */
  largerSizes?: ReactNode;
}

export function ImageStudioMoreOptions({
  selectedImageVariant,
  imageBusy,
  imageNegativePrompt,
  onImageNegativePromptChange,
  imageReferences,
  imageReferenceStrength,
  onImageReferenceStrengthChange,
  imageMinSide,
  imageMaxSide,
  imageWidth,
  onImageWidthChange,
  imageHeight,
  onImageHeightChange,
  imageBatchSize,
  onImageBatchSizeChange,
  imageUseRandomSeed,
  onImageUseRandomSeedChange,
  imageSeedInput,
  onImageSeedInputChange,
  largerSizes,
}: ImageStudioMoreOptionsProps) {
  const { t } = useTranslation("studio");
  return (
    <>
              {selectedImageVariant?.acceptsNegativePrompt !== false ? (
                <label>
                  {t("image.negativePrompt", { defaultValue: "Negative prompt" })}
                  <textarea
                    className="text-input prompt-area prompt-area--secondary"
                    rows={3}
                    placeholder={t("imageStudio.negativePrompt.placeholder", {
                      defaultValue: "blurry, deformed hands, extra limbs, overexposed",
                    })}
                    value={imageNegativePrompt}
                    onChange={(event) => onImageNegativePromptChange(event.target.value)}
                  />
                </label>
              ) : null}

              {selectedImageVariant?.maxReferenceImages === 1 && imageReferences.length > 0 ? (
                <label>
                  {t("inputImage.strength")} ({imageReferenceStrength.toFixed(2)})
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={imageReferenceStrength}
                    disabled={imageBusy}
                    onChange={(event) => onImageReferenceStrengthChange(Number(event.target.value))}
                  />
                </label>
              ) : null}

              <div className="field-grid image-field-grid">
                <label>
                  {t("imageStudio.fields.width", { defaultValue: "Width" })}
                  <input
                    className="text-input"
                    type="number"
                    min={imageMinSide}
                    max={imageMaxSide}
                    step={64}
                    value={imageWidth}
                    onChange={(event) => onImageWidthChange(Number(event.target.value) || 1024)}
                    onBlur={() => onImageWidthChange(clampStudioSide(imageWidth, { maxSide: imageMaxSide, minSide: imageMinSide }, 1024))}
                  />
                </label>
                <label>
                  {t("imageStudio.fields.height", { defaultValue: "Height" })}
                  <input
                    className="text-input"
                    type="number"
                    min={imageMinSide}
                    max={imageMaxSide}
                    step={64}
                    value={imageHeight}
                    onChange={(event) => onImageHeightChange(Number(event.target.value) || 1024)}
                    onBlur={() => onImageHeightChange(clampStudioSide(imageHeight, { maxSide: imageMaxSide, minSide: imageMinSide }, 1024))}
                  />
                </label>
                <label>
                  {t("imageStudio.fields.images", { defaultValue: "Images" })}
                  <input
                    className="text-input"
                    type="number"
                    min={1}
                    max={4}
                    value={imageBatchSize}
                    onChange={(event) => onImageBatchSizeChange(Math.max(1, Math.min(4, Number(event.target.value) || 1)))}
                  />
                </label>
                <label className="checkbox-card">
                  <span className="checkbox-card-label">{t("imageStudio.fields.randomSeed", { defaultValue: "Random seed" })}</span>
                  <input
                    type="checkbox"
                    checked={imageUseRandomSeed}
                    onChange={(event) => onImageUseRandomSeedChange(event.target.checked)}
                  />
                </label>
              </div>

              {!imageUseRandomSeed ? (
                <label>
                  {t("imageStudio.fields.seed", { defaultValue: "Seed" })}
                  <input
                    className="text-input"
                    type="number"
                    min={0}
                    max={2147483647}
                    value={imageSeedInput}
                    onChange={(event) => onImageSeedInputChange(event.target.value)}
                  />
                </label>
              ) : null}
      {largerSizes}
    </>
  );
}
