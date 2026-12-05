/**
 * Image Studio's first inputs: a run elsewhere, the empty state or the download callout when the model is not on
 * disk, the prompt, and the start or reference pictures the model takes.
 */
import { useTranslation } from "react-i18next";
import { RunningElsewhere } from "../../components/RunningElsewhere";
import { InputImagePicker } from "../../components/InputImagePicker";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { ImageStudioDownloadCallout } from "./ImageStudioDownloadCallout";
import type { ImageStudioTabProps } from "./imageStudioProps";

type InputsProps = Pick<
  ImageStudioTabProps,
  | "imageBusy"
  | "selectedImageVariant"
  | "onActiveTabChange"
  | "onImageDownload"
  | "onCancelImageDownload"
  | "onDeleteImageDownload"
  | "onOpenExternalUrl"
  | "imagePrompt"
  | "onImagePromptChange"
  | "imageReferences"
  | "onImageReferencesChange"
  | "imageOutputs"
> & {
  hasInstalledImageModels: boolean;
  selectedImageDownload: ImageStudioTabProps["activeImageDownloads"][string] | undefined;
};

export function ImageStudioInputs({
  imageBusy,
  hasInstalledImageModels,
  selectedImageVariant,
  selectedImageDownload,
  onActiveTabChange,
  onImageDownload,
  onCancelImageDownload,
  onDeleteImageDownload,
  onOpenExternalUrl,
  imagePrompt,
  onImagePromptChange,
  imageReferences,
  onImageReferencesChange,
  imageOutputs,
}: InputsProps) {
  const { t } = useTranslation("studio");
  return (
    <div className="control-stack">
      <RunningElsewhere kind="image" ownRunActive={imageBusy} />

      {!hasInstalledImageModels ? (
        <div className="callout image-callout">
          <p>
            {t("imageStudio.noModelsCallout.message", {
              defaultValue:
                "You don't have any image models downloaded yet. Head to Images > Models to browse and install one, then come back here to generate.",
            })}
          </p>
          <div className="button-row">
            <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("image", "available"))}>
              {t("imageStudio.noModelsCallout.openDiscover", { defaultValue: "Open Image Models" })}
            </button>
          </div>
        </div>
      ) : null}

      {selectedImageVariant && !selectedImageVariant.availableLocally ? (
        <ImageStudioDownloadCallout
          selectedImageVariant={selectedImageVariant}
          selectedImageDownload={selectedImageDownload}
          onImageDownload={onImageDownload}
          onCancelImageDownload={onCancelImageDownload}
          onDeleteImageDownload={onDeleteImageDownload}
          onOpenExternalUrl={onOpenExternalUrl}
          onOpenSettings={() => onActiveTabChange("settings")}
        />
      ) : null}

      <label>
        <span className="prompt-label-row">
          {t("imageStudio.prompt.label", { defaultValue: "Prompt" })}
        </span>
        <textarea
          className="text-input prompt-area"
          rows={5}
          placeholder={t("imageStudio.prompt.placeholder", {
            defaultValue:
              "Moody cinematic alleyway after rain, neon reflections, 35mm photo, shallow depth of field",
          })}
          value={imagePrompt}
          onChange={(event) => onImagePromptChange(event.target.value)}
        />
      </label>

      {(selectedImageVariant?.maxReferenceImages ?? 0) > 0 ? (
        <InputImagePicker
          label={t(
            (selectedImageVariant?.maxReferenceImages ?? 0) > 1 ? "inputImage.referenceLabelMany" : "inputImage.referenceLabel",
          )}
          hint={t(
            (selectedImageVariant?.maxReferenceImages ?? 0) > 1 ? "inputImage.referenceHintMany" : "inputImage.referenceHintOne",
            { max: selectedImageVariant?.maxReferenceImages ?? 1 },
          )}
          images={imageReferences}
          max={selectedImageVariant?.maxReferenceImages ?? 1}
          onChange={onImageReferencesChange}
          gallery={imageOutputs}
          disabled={imageBusy}
        />
      ) : null}
    </div>
  );
}
