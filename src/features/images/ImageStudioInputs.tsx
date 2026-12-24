/**
 * Image Studio's first inputs: a run elsewhere, the one card of a Studio without a model or the download callout when
 * the model is not on disk, the prompt, and the start or reference pictures the model takes.
 */
import { useTranslation } from "react-i18next";
import { RunningElsewhere } from "../../components/RunningElsewhere";
import { InputImagePicker } from "../../components/InputImagePicker";
import { WordsOnlyNotice } from "../../components/studio/ModelAdvice";
import { recommendedFor } from "../../components/studio/adviceText";
import { FirstModelCard } from "../../components/studio/FirstModelCard";
import { PromptLength } from "../../components/studio/PromptLength";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { imageDownloadRepo } from "../../utils";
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
  | "imageCatalog"
  | "onSelectedImageModelIdChange"
  | "backendOnline"
  | "imageRuntimeStatus"
> & {
  /** False while no model is installed and none is on its way: the card is all there is to do. */
  formShown: boolean;
  selectedImageDownload: ImageStudioTabProps["activeImageDownloads"][string] | undefined;
};

export function ImageStudioInputs({
  imageBusy,
  formShown,
  backendOnline,
  imageRuntimeStatus,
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
  imageCatalog,
  onSelectedImageModelIdChange,
}: InputsProps) {
  const { t } = useTranslation("studio");
  const maxPictures = selectedImageVariant?.maxReferenceImages ?? 0;
  if (!formShown) {
    return (
      <div className="control-stack">
        <RunningElsewhere kind="image" ownRunActive={imageBusy} />
        <FirstModelCard
          kind="image"
          rows={imageCatalog.flatMap((family) => family.variants)}
          jobs={["pictures", "pictures-look"]}
          selected={selectedImageVariant}
          engineLater={(row) => row.engine !== "mflux" && row.engine !== "sdcpp" && !imageRuntimeStatus.realGenerationAvailable}
          disabled={!backendOnline}
          onDownload={(row) => {
            onSelectedImageModelIdChange(row.id);
            onImageDownload(imageDownloadRepo(row), row.id);
          }}
          onOpenModels={() => onActiveTabChange(modelsPageRequest("image", "available"))}
          onOpenExternalUrl={onOpenExternalUrl}
          onOpenSettings={() => onActiveTabChange("settings")}
        />
      </div>
    );
  }
  return (
    <div className="control-stack">
      <RunningElsewhere kind="image" ownRunActive={imageBusy} />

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
      <PromptLength text={imagePrompt} />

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
      {maxPictures > 0 && imageReferences.length > maxPictures ? (
        // Pictures added for a model that takes more stay listed; the run sends the first ones only.
        <p className="caution-text" role="note">
          {t("advice.extraLeftOut", {
            max: maxPictures,
            defaultValue: "{max, plural, one {Only the first picture is used: this model takes one.} other {Only the first # pictures are used: this model takes no more.}}",
          })}
        </p>
      ) : null}
      {maxPictures > 0 ? null : selectedImageVariant && imageReferences.length > 0 ? (
        <WordsOnlyNotice
          model={selectedImageVariant.name}
          about="picture"
          recommended={recommendedFor(imageCatalog.flatMap((family) => family.variants), "pictures-look")}
          onSwitch={onSelectedImageModelIdChange}
          onGet={() => onActiveTabChange(modelsPageRequest("image", "available"))}
          onRemove={() => onImageReferencesChange([])}
        />
      ) : null}
    </div>
  );
}
