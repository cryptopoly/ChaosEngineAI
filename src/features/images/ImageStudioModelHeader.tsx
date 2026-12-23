/**
 * Image Studio's model picker (installed models only) with one status line under it (D0173). The runtime facts
 * sit behind the line's Details; the engine banner stays in view when it has something to act on.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { EngineMissingNotice } from "../../components/EngineMissingNotice";
import { MfluxEngineBanner } from "../../components/MfluxEngineBanner";
import { ModelAdviceLine } from "../../components/studio/ModelAdvice";
import { EmptyPickNote } from "../../components/studio/EmptyPickNote";
import { adviceOptionLabel, recommendedFamiliesFirst, recommendedFor } from "../../components/studio/adviceText";
import { engineStatusText } from "../../components/studio/engineText";
import { StudioStatusLine } from "../../components/studio/StudioStatusLine";
import type { UseMfluxInstallReturn } from "../../hooks/useMfluxInstall";
import { useSdcppCheck } from "../../hooks/useSdcppInstall";
import type { AdviceJob, ImageModelFamily, ImageModelVariant, ImageOutputArtifact, ModelAdvicePick } from "../../types";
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
  /** Every catalogue row (installed or not): the recommended model is named even before it is downloaded. */
  imageCatalog: ImageModelFamily[];
  /** True once the person has added a picture: the advice is then for keeping a character's look. */
  hasPictures: boolean;
  /** The first catalogue and runtime answers have not arrived yet: say so instead of "No models installed". */
  checking?: boolean;
  onGetModel: (pick?: ModelAdvicePick) => void;
  mfluxInstall: UseMfluxInstallReturn;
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
  imageCatalog,
  hasPictures,
  checking = false,
  onGetModel,
  mfluxInstall,
}: ImageStudioModelHeaderProps) {
  const { t } = useTranslation("studio");
  const jobs: AdviceJob[] = [hasPictures ? "pictures-look" : "pictures"];
  const rows = imageCatalog.flatMap((family) => family.variants);
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const onDisk = Boolean(selectedImageVariant?.availableLocally) || selectedImageDownloadComplete;
  const engineGap = selectedImageVariant?.engineMissing ?? null;
  // The engine would not help a model that takes more than all the memory: the memory warning below says so instead.
  const tooLarge = Boolean(selectedImageVariant?.fit?.overTotal);
  const engineCheck = useSdcppCheck(engineGap, selectedImageVariant?.id);
  const statusLabel = imageBusy && selectedImageWillLoadOnGenerate
    ? t("imageStudio.badges.loadingIntoMemory", { defaultValue: "Loading into memory" })
    : !selectedImageVariant?.availableLocally && selectedImageDownloadComplete
      ? t("imageStudio.badges.downloaded", { defaultValue: "Downloaded" })
      : onDisk && engineGap
        ? engineStatusText(engineGap, engineCheck)
        : undefined;

  if (checking) {
    return (
      <div className="control-stack image-studio__model">
        <label>
          {t("image.modelLabel", { defaultValue: "Model" })}
          <select className="text-input" value="" disabled aria-busy="true">
            <option value="">{t("image.checkingModels", { defaultValue: "Checking models…" })}</option>
          </select>
        </label>
      </div>
    );
  }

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
            recommendedFamiliesFirst(installedCatalog, jobs).map((family) => (
              <optgroup key={family.id} label={family.name}>
                {family.variants.map((variant) => (
                  <option key={variant.id} value={variant.id}>
                    {adviceOptionLabel(tf, variant.name, variant, jobs)}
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
          state={!onDisk || engineGap ? "notInstalled" : selectedImageLoaded ? "ready" : "loadsOnFirstRun"}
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
                {selectedImageLoaded ? <span className="badge success">{t("imageStudio.badges.loadedInMemory", { defaultValue: "Loaded in memory" })}</span> : null}
                {selectedImageWillLoadOnGenerate ? <span className="badge subtle">{t("imageStudio.badges.loadsOnFirstGenerate", { defaultValue: "Loads on first generate" })}</span> : null}
              </div>
              {runtimeNeedsAttention ? null : runtimeBanner}
            </>
          }
        />
      ) : null}
      {/* After the status line: one quiet line, open for the better options (MEDIA-15). */}
      <ModelAdviceLine
        pictureInput={selectedImageVariant?.pictureInput}
        row={selectedImageVariant}
        jobs={jobs}
        suggest={recommendedFor(rows, jobs[0])}
        onGet={onGetModel}
        forPictures={recommendedFor(rows, "pictures-look")}
        onSwitch={onSelectedImageModelIdChange}
        quiet
      />
      {/* With nothing installed the callout below has the button. */}
      <EmptyPickNote kind="image" rows={rows} jobs={["pictures", "pictures-look"]} said={engineGap} onOpenModels={hasInstalledImageModels ? onGetModel : undefined} />
      <MfluxEngineBanner
        modelNeedsMflux={!tooLarge && Boolean(selectedImageVariant?.runtime?.toLowerCase().includes("mflux"))}
        install={mfluxInstall}
      />
      <EngineMissingNotice key={selectedImageVariant?.id} gap={tooLarge ? null : engineGap} />
      {runtimeNeedsAttention || !selectedImageVariant ? runtimeBanner : null}
    </div>
  );
}
