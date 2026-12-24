/**
 * Image Studio's pinned cost strip (D0173): time and memory beside Generate, the danger acknowledgement, the busy
 * line, and why Generate is off when there is no runnable model or runtime (the backend refuses too).
 */
import { useTranslation } from "react-i18next";
import { RunEstimateStrip, type EstimateBasis, type EstimateRisk } from "../../components/RunEstimateStrip";
import { engineMissingText } from "../../components/studio/engineText";
import { dangerBlocked } from "../../components/studioGating";
import type { useBusyAdvice } from "../../hooks/useBusyAdvice";
import { useSdcppCheck } from "../../hooks/useSdcppInstall";
import type { ImageModelVariant, ImageRuntimeStatus } from "../../types";
import type { assessImageGenerationSafety } from "../../utils/images";

interface ImageStudioGenerateStripProps {
  selectedImageVariant: ImageModelVariant | null;
  selectedImageDownloadComplete: boolean;
  variantEngine: string | null;
  imageRuntimeStatus: ImageRuntimeStatus;
  imageBusy: boolean;
  imageBusyLabel: string | null;
  imageSafety: ReturnType<typeof assessImageGenerationSafety>;
  imageRiskShown: EstimateRisk;
  dangerOverrideAck: boolean;
  onAckChange: (checked: boolean) => void;
  seconds: number | null;
  basis: EstimateBasis | null;
  busyAdvice: ReturnType<typeof useBusyAdvice>;
  onSubmit: () => void;
}

export function ImageStudioGenerateStrip({
  selectedImageVariant,
  selectedImageDownloadComplete,
  variantEngine,
  imageRuntimeStatus,
  imageBusy,
  imageBusyLabel,
  imageSafety,
  imageRiskShown,
  dangerOverrideAck,
  onAckChange,
  seconds,
  basis,
  busyAdvice,
  onSubmit,
}: ImageStudioGenerateStripProps) {
  const { t } = useTranslation("studio");
  const engineCheck = useSdcppCheck(selectedImageVariant?.engineMissing, selectedImageVariant?.id);
  const imageGenerateBlockedByDanger = Boolean(imageSafety.cannotRun) || dangerBlocked(imageSafety.riskLevel, dangerOverrideAck);
  // No real model, engine or runtime: Generate stays off and says why, as in Video Studio (the backend refuses too).
  const imageNotReadyReason: string | null = !selectedImageVariant || imageBusy
    ? null
    : !(selectedImageVariant.availableLocally || selectedImageDownloadComplete)
      ? t("imageStudio.disabled.notInstalled", {
          defaultValue: "{name} is not installed locally yet. Download it from Images > Models.",
          name: selectedImageVariant.name,
        })
      // Before the engine: installing one does not help a model that takes more than all the memory.
      : imageSafety.cannotRun && imageSafety.reason
        ? imageSafety.reason
      : selectedImageVariant.engineMissing
        ? engineMissingText(selectedImageVariant.engineMissing, engineCheck)
      : variantEngine !== "mflux" && variantEngine !== "sdcpp" && !imageRuntimeStatus.realGenerationAvailable
        ? (imageRuntimeStatus.message || t("imageStudio.disabled.runtimeNotReady", { defaultValue: "Image runtime is not ready." }))
        : null;
  const imageGenerateDisabled =
    imageBusy || !selectedImageVariant || imageGenerateBlockedByDanger || imageNotReadyReason !== null;
  const imageGenerateTitle = imageNotReadyReason
    ? imageNotReadyReason
    : imageSafety.cannotRun
    ? imageSafety.reason ?? undefined
    : imageGenerateBlockedByDanger
    ? imageSafety.onlyJust
      ? t("picturePages.onlyJustBlocked", { defaultValue: "Only just enough memory: tick \"Run anyway\" to go ahead." })
      : t("imageStudio.generateTitle.dangerBlocked", {
        defaultValue: "Danger-level configuration — tick the acknowledgement in the run estimate to proceed.",
      })
    : imageBusy
      ? t("imageStudio.generateTitle.generating", { defaultValue: "Generating..." })
      : !selectedImageVariant
        ? t("imageStudio.generateTitle.selectModel", { defaultValue: "Select a model first." })
        : t("imageStudio.generateTitle.ready", { defaultValue: "Generate this image." });

  return (
    <>
      <RunEstimateStrip
        hideUnknown
        onProcessor={selectedImageVariant?.fit?.onProcessor}
        seconds={seconds}
        peakGb={selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.estimatedPeakGb : null}
        totalGb={selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.deviceMemoryGb : null}
        diskMb={null}
        basis={basis}
        risk={selectedImageVariant ? imageRiskShown : "safe"}
        cardMemoryUnknown={imageSafety.cardMemoryUnknown}
        busy={busyAdvice}
        ack={imageSafety.cannotRun ? undefined : { checked: dangerOverrideAck, onChange: onAckChange }}
        action={
          <button
            className="primary-button"
            type="button"
            onClick={onSubmit}
            disabled={imageGenerateDisabled}
            title={imageGenerateTitle}
          >
            {imageBusy
              ? t("image.generating", { defaultValue: "Generating..." })
              : t("image.generate", { defaultValue: "Generate" })}
          </button>
        }
      />
      {imageBusyLabel ? (
        <p className="busy-indicator" role="status"><span className="busy-dot" />{imageBusyLabel}</p>
      ) : null}
      {imageNotReadyReason ? (
        <p className="muted-text image-studio__not-ready">{t("imageStudio.disabledHint", {
          defaultValue: "Generate disabled: {reason}",
          reason: imageNotReadyReason,
        })}</p>
      ) : null}
    </>
  );
}
