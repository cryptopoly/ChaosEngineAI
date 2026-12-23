import type { ReactNode } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type { ActionMenuItem } from "./ActionMenu";
import { MediaLibraryCard } from "./MediaLibraryCard";
import { OutputImage } from "./OutputImage";
import { ProjectChip } from "./ProjectFilter";
import type { ImageModelFamily, ImageOutputArtifact, ImageUpscaleInfo } from "../types";
import {
  findImageVariantById,
  imageOrientation,
} from "../utils/images";
import {
  number,
  formatImageTimestamp,
  formatImageAccessError,
  isGatedImageAccessError,
} from "../utils/format";

export interface ImageOutputCardProps {
  artifact: ImageOutputArtifact;
  imageCatalog: ImageModelFamily[];
  imageBusy: boolean;
  onOpenExternalUrl: (url: string) => void;
  onUseSameSettings: (artifact: ImageOutputArtifact) => void;
  onVarySeed: (artifact: ImageOutputArtifact) => void;
  onRevealPath: (path: string) => void;
  onDelete: (artifactId: string) => void;
  onNavigateSettings: () => void;
  /** More menu items, before Delete (Use in storyboard). */
  menuExtra?: ActionMenuItem[];
  /** Under the action row (the storyboard menu once it was asked for). */
  footer?: ReactNode;
}

/** "Upscaled 2x from 1024 x 1024", in place of steps, guidance and seed, which an upscaled copy does not have. */
export function upscaledFrom(t: TFunction<"common">, upscale: ImageUpscaleInfo): string {
  return t("imageOutputCard.upscaledFrom", {
    defaultValue: "Upscaled {scale}x from {width} x {height}",
    scale: upscale.scale,
    width: String(upscale.sourceWidth),
    height: String(upscale.sourceHeight),
  });
}

/** A saved picture as the shared library card: the picture, its prompt as the title, the model under it, two actions and a menu. */
export function ImageOutputCard({
  artifact,
  imageCatalog,
  imageBusy,
  onOpenExternalUrl,
  onUseSameSettings,
  onVarySeed,
  onRevealPath,
  onDelete,
  onNavigateSettings,
  menuExtra = [],
  footer,
}: ImageOutputCardProps) {
  const { t } = useTranslation("common");
  // Until the models are read nobody can say whether this picture's own is here.
  const modelsUnknown = imageCatalog.length === 0;
  const artifactVariant = findImageVariantById(imageCatalog, artifact.modelId);
  const friendlyRuntimeNote = formatImageAccessError(artifact.runtimeNote, artifactVariant);
  const artifactNeedsGatedAccess = isGatedImageAccessError(artifact.runtimeNote);
  // 1 or less is no guidance. A picture saved before that was kept so has a figure its model never read.
  const guided = artifact.guidance > 1 && artifactVariant?.acceptsGuidance !== false;
  const figures = [
    `${artifact.width} x ${artifact.height}`,
    ...(artifact.upscale
      ? [upscaledFrom(t, artifact.upscale)]
      : [
          t("imageOutputCard.stepsCount", { defaultValue: "{count} steps", count: artifact.steps }),
          ...(guided ? [t("imageOutputCard.cfgLabel", { defaultValue: "CFG {value}", value: artifact.guidance })] : []),
          t("imageOutputCard.seedLabel", { defaultValue: "Seed {value}", value: artifact.seed }),
        ]),
    t("imageOutputCard.durationSeconds", { defaultValue: "{value}s", value: number(artifact.durationSeconds) }),
  ].join(" · ");
  return (
    <MediaLibraryCard
      className="image-output-card"
      media={<OutputImage src={artifact.previewUrl} alt={artifact.prompt} className="image-output-preview" explain />}
      // Titled by what was asked for, cut to two lines; the model and engine are in the meta line (MEDIA-23).
      title={artifact.prompt ? <span className="gallery-card__prompt-title" title={artifact.prompt}>{artifact.prompt}</span> : artifact.modelName}
      meta={[artifact.prompt ? artifact.modelName : null, artifact.runtimeLabel, formatImageTimestamp(artifact.createdAt)].filter(Boolean).join(" · ")}
      chips={
        artifact.runtimeLabel || artifact.projectName ? (
          <>
            {artifact.projectName ? <ProjectChip name={artifact.projectName} /> : null}
            {artifact.runtimeLabel ? <span className="badge muted">{imageOrientation(artifact.width, artifact.height)}</span> : null}
          </>
        ) : null
      }
      detail={figures}
      body={
        artifact.runtimeNote ? (
          <>
            <p className="muted-text gallery-card__note">{friendlyRuntimeNote}</p>
            {artifactNeedsGatedAccess && artifactVariant ? (
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(artifactVariant.link)}>
                  {t("imageOutputCard.huggingFace", { defaultValue: "Hugging Face" })}
                </button>
                <button className="secondary-button" type="button" onClick={onNavigateSettings}>
                  {t("imageOutputCard.settings", { defaultValue: "Settings" })}
                </button>
              </div>
            ) : null}
          </>
        ) : null
      }
      buttons={[
        // An upscaled copy was made from a picture, not from settings, so there is nothing to reuse or vary.
        ...(artifact.upscale
          ? []
          : [
              {
                id: "use-settings",
                label: t("imageOutputCard.useSameSettings", { defaultValue: "Use same settings" }),
                onClick: () => onUseSameSettings(artifact),
                disabled: modelsUnknown,
              },
              {
                id: "vary-seed",
                label: t("imageOutputCard.varySeed", { defaultValue: "Vary seed" }),
                onClick: () => onVarySeed(artifact),
                disabled: imageBusy || modelsUnknown,
              },
            ]),
        {
          id: "open",
          label: t("imageOutputCard.open", { defaultValue: "Open" }),
          onClick: () => onOpenExternalUrl(artifact.imagePath as string),
          disabled: !artifact.imagePath,
        },
        {
          id: "reveal",
          label: t("imageOutputCard.reveal", { defaultValue: "Reveal" }),
          onClick: () => onRevealPath(artifact.imagePath as string),
          disabled: !artifact.imagePath,
        },
      ]}
      menu={[
        ...menuExtra,
        {
          id: "delete",
          label: t("imageOutputCard.delete", { defaultValue: "Delete" }),
          danger: true,
          onSelect: () => onDelete(artifact.artifactId),
        },
      ]}
      menuLabel={t("imageOutputCard.more", { defaultValue: "More actions" })}
      footer={footer}
    />
  );
}
