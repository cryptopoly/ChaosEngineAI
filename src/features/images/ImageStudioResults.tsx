/**
 * Image Studio's result column: the newest image large (or one picked from the strip), Use settings, Vary and
 * Upscale this as buttons with Open, Reveal and Delete in the menu, then the recent images and the way to the Gallery.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { HiddenRunPlace } from "../../components/HiddenRun";
import { upscaledFrom } from "../../components/ImageOutputCard";
import { OutputImage } from "../../components/OutputImage";
import { StudioResultArea } from "../../components/studio/StudioResultArea";
import { summaryLine } from "../../components/studioSummary";
import type { ImageModelFamily, ImageOutputArtifact } from "../../types";
import { formatImageAccessError, isGatedImageAccessError, number } from "../../utils/format";
import { findImageVariantById } from "../../utils/images";
import { canUpscale } from "../image/upscaleLogic";

export interface ImageStudioResultsProps {
  recentImageOutputs: ImageOutputArtifact[];
  imageCatalog: ImageModelFamily[];
  imageBusy: boolean;
  /** False while there is no model: the form to write a prompt in is not there yet. */
  hasModels?: boolean;
  onUseSameImageSettings: (artifact: ImageOutputArtifact) => void;
  onVaryImageSeed: (artifact: ImageOutputArtifact) => void;
  onOpenExternalUrl: (url: string) => void;
  onRevealPath: (path: string) => void;
  onDeleteImageArtifact: (id: string) => void;
  onUpscaleImage: (artifact: ImageOutputArtifact) => void;
  onOpenImageGallery: () => void;
  onOpenSettings: () => void;
}

export function ImageStudioResults({
  recentImageOutputs,
  imageCatalog,
  imageBusy,
  hasModels = true,
  onUseSameImageSettings,
  onVaryImageSeed,
  onOpenExternalUrl,
  onRevealPath,
  onDeleteImageArtifact,
  onUpscaleImage,
  onOpenImageGallery,
  onOpenSettings,
}: ImageStudioResultsProps) {
  const { t } = useTranslation("studio");
  const { t: tCommon } = useTranslation("common");
  const [pickedId, setPickedId] = useState<string | null>(null);
  const newestId = recentImageOutputs[0]?.artifactId ?? null;
  // A new image takes the large slot, whatever was picked before.
  useEffect(() => setPickedId(null), [newestId]);
  const shown = recentImageOutputs.find((artifact) => artifact.artifactId === pickedId) ?? recentImageOutputs[0] ?? null;

  const variant = shown ? findImageVariantById(imageCatalog, shown.modelId) : null;
  const gated = shown ? isGatedImageAccessError(shown.runtimeNote) : false;

  return (
    <StudioResultArea
      label={t("image.recentOutputsTitle", { defaultValue: "Recent outputs" })}
      media={shown ? <OutputImage src={shown.previewUrl} alt={shown.prompt} large /> : null}
      status={<HiddenRunPlace kind="image" />}
      caption={
        shown
          ? summaryLine([
              shown.prompt,
              shown.modelName,
              `${shown.width} x ${shown.height}`,
              ...(shown.upscale
                ? [upscaledFrom(tCommon, shown.upscale)]
                : [
                    tCommon("imageOutputCard.stepsCount", { defaultValue: "{count} steps", count: shown.steps }),
                    tCommon("imageOutputCard.seedLabel", { defaultValue: "Seed {value}", value: shown.seed }),
                  ]),
              tCommon("imageOutputCard.durationSeconds", { defaultValue: "{value}s", value: number(shown.durationSeconds) }),
            ])
          : undefined
      }
      note={
        shown?.runtimeNote ? (
          <div className="image-studio__result-note">
            <p className="muted-text">{formatImageAccessError(shown.runtimeNote, variant)}</p>
            {gated && variant ? (
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(variant.link)}>
                  {tCommon("imageOutputCard.huggingFace", { defaultValue: "Hugging Face" })}
                </button>
                <button className="secondary-button" type="button" onClick={onOpenSettings}>
                  {tCommon("imageOutputCard.settings", { defaultValue: "Settings" })}
                </button>
              </div>
            ) : null}
          </div>
        ) : undefined
      }
      actions={
        shown
          ? [
              // An upscaled copy was made from a picture, not from settings, so there is nothing to reuse or vary.
              ...(shown.upscale
                ? []
                : [
                    {
                      id: "use-settings",
                      label: tCommon("imageOutputCard.useSameSettings", { defaultValue: "Use same settings" }),
                      onSelect: () => onUseSameImageSettings(shown),
                      disabled: imageCatalog.length === 0,
                    },
                    {
                      id: "vary",
                      label: tCommon("imageOutputCard.varySeed", { defaultValue: "Vary seed" }),
                      onSelect: () => onVaryImageSeed(shown),
                      disabled: imageBusy || imageCatalog.length === 0,
                    },
                  ]),
              // Upscale this sits beside the result, as on Video Studio (MEDIA-16); it opens the same dialog.
              ...(canUpscale(shown)
                ? [{
                    id: "upscale",
                    label: t("imageUpscale.upscaleThis", { defaultValue: "Upscale this" }),
                    onSelect: () => onUpscaleImage(shown),
                    disabled: imageBusy,
                  }]
                : []),
              {
                id: "open",
                label: tCommon("imageOutputCard.open", { defaultValue: "Open" }),
                onSelect: () => onOpenExternalUrl(shown.imagePath as string),
                disabled: !shown.imagePath,
              },
            ]
          : []
      }
      // Upscale this joins the two buttons; Open stays in the menu either way.
      buttonLimit={shown && canUpscale(shown) ? 3 : 2}
      menu={
        shown
          ? [
              {
                id: "reveal",
                label: tCommon("imageOutputCard.reveal", { defaultValue: "Reveal" }),
                onSelect: () => onRevealPath(shown.imagePath as string),
                disabled: !shown.imagePath,
              },
              {
                id: "delete",
                label: tCommon("imageOutputCard.delete", { defaultValue: "Delete" }),
                onSelect: () => onDeleteImageArtifact(shown.artifactId),
                danger: true,
              },
            ]
          : []
      }
      recent={recentImageOutputs.map((artifact) => ({
        id: artifact.artifactId,
        label: artifact.prompt,
        thumb: <OutputImage src={artifact.previewUrl} alt="" />,
      }))}
      selectedId={shown?.artifactId ?? null}
      onSelect={setPickedId}
      onOpenGallery={onOpenImageGallery}
      galleryLabel={t("imageStudio.recent.openGallery", { defaultValue: "Open Gallery" })}
      emptyText={
        hasModels
          ? t("imageStudio.recent.emptyHint", {
              defaultValue: "Nothing here yet. Write a prompt and press Generate image; every image is saved to the Gallery.",
            })
          : t("picturePages.first.emptyResult", { defaultValue: "Your pictures show here once an image model is installed." })
      }
    />
  );
}
