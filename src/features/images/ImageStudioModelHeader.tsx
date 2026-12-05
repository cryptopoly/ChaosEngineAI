/**
 * Image Studio's model picker (installed models only) with one status line under it (D0173). The runtime facts
 * sit behind the line's Details; the engine banner stays in view when it has something to act on.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { MfluxEngineBanner } from "../../components/MfluxEngineBanner";
import { StudioStatusLine } from "../../components/studio/StudioStatusLine";
import type { ImageModelFamily, ImageModelVariant, ImageOutputArtifact } from "../../types";
import { sizeLabel } from "../../utils";

interface ImageStudioModelHeaderProps {
  installedCatalog: ImageModelFamily[];
  hasInstalledImageModels: boolean;
  selectedImageModelId: string;
  onSelectedImageModelIdChange: (id: string) => void;
  selectedImageVariant: ImageModelVariant | null;
  selectedImageFamily: ImageModelFamily | null;
  selectedImageLoaded: boolean;
  selectedImageWillLoadOnGenerate: boolean;
  selectedImageDownloadComplete: boolean;
  imageBusy: boolean;
  imageOutputs: ImageOutputArtifact[];
  runtimeBanner: ReactNode;
  runtimeNeedsAttention: boolean;
}

export function ImageStudioModelHeader({
  installedCatalog,
  hasInstalledImageModels,
  selectedImageModelId,
  onSelectedImageModelIdChange,
  selectedImageVariant,
  selectedImageFamily,
  selectedImageLoaded,
  selectedImageWillLoadOnGenerate,
  selectedImageDownloadComplete,
  imageBusy,
  imageOutputs,
  runtimeBanner,
  runtimeNeedsAttention,
}: ImageStudioModelHeaderProps) {
  const { t } = useTranslation("studio");
  const onDisk = Boolean(selectedImageVariant?.availableLocally) || selectedImageDownloadComplete;
  const statusLabel = imageBusy && selectedImageWillLoadOnGenerate
    ? t("imageStudio.badges.loadingIntoMemory", { defaultValue: "Loading Into Memory" })
    : !selectedImageVariant?.availableLocally && selectedImageDownloadComplete
      ? t("imageStudio.badges.downloaded", { defaultValue: "Downloaded" })
      : undefined;

  return (
    <div className="control-stack image-studio__model">
      <label>
        {t("image.modelLabel", { defaultValue: "Model" })}
        <select
          className="text-input"
          value={hasInstalledImageModels ? selectedImageModelId : ""}
          onChange={(event) => onSelectedImageModelIdChange(event.target.value)}
          disabled={!hasInstalledImageModels}
        >
          {hasInstalledImageModels ? (
            installedCatalog.map((family) => (
              <optgroup key={family.id} label={family.name}>
                {family.variants.map((variant) => (
                  <option key={variant.id} value={variant.id}>
                    {variant.name}
                  </option>
                ))}
              </optgroup>
            ))
          ) : (
            <option value="">{t("image.noModelsOption", { defaultValue: "No models installed — download one from Images > Models" })}</option>
          )}
        </select>
      </label>
      {selectedImageVariant ? (
        <StudioStatusLine
          state={!onDisk ? "notInstalled" : selectedImageLoaded ? "ready" : "loadsOnFirstRun"}
          label={statusLabel}
          sizeGb={selectedImageVariant.sizeGb}
          details={
            <>
              <p className="muted-text image-studio__details-line">
                {`${selectedImageVariant.name} / ${selectedImageVariant.runtimeLabel || selectedImageVariant.runtime} / ${imageOutputs.length} ${t("image.savedOutputsLabel", { defaultValue: "saved outputs" })}`}
              </p>
              <div className="chip-row">
                <span className="badge muted">{selectedImageFamily?.name ?? selectedImageVariant.provider}</span>
                <span className="badge muted">{selectedImageVariant.recommendedResolution}</span>
                <span className="badge muted">{sizeLabel(selectedImageVariant.sizeGb)}</span>
                {selectedImageVariant.availableLocally ? <span className="badge success">{t("imageStudio.badges.installed", { defaultValue: "Installed" })}</span> : null}
                {selectedImageLoaded ? <span className="badge success">{t("imageStudio.badges.loadedInMemory", { defaultValue: "Loaded In Memory" })}</span> : null}
                {selectedImageWillLoadOnGenerate ? <span className="badge subtle">{t("imageStudio.badges.loadsOnFirstGenerate", { defaultValue: "Loads On First Generate" })}</span> : null}
              </div>
              {runtimeNeedsAttention ? null : runtimeBanner}
            </>
          }
        />
      ) : null}
      <MfluxEngineBanner
        modelNeedsMflux={Boolean(selectedImageVariant?.runtime?.toLowerCase().includes("mflux"))}
      />
      {runtimeNeedsAttention || !selectedImageVariant ? runtimeBanner : null}
    </div>
  );
}
