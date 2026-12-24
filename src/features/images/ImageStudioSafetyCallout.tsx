/**
 * Image Studio: the memory warning shown before a run that may struggle (caution) or is likely to crash the
 * backend (danger), with the safer size or a way to smaller models. The danger override tick box lives in the
 * run estimate. Moved out of ImageStudioTab unchanged.
 */
import { useTranslation } from "react-i18next";
import { formatGb } from "../../utils/format";
import type { assessImageGenerationSafety } from "../../utils/images";

export interface ImageStudioSafetyCalloutProps {
  imageSafety: ReturnType<typeof assessImageGenerationSafety>;
  imageBusy: boolean;
  onApplySafe: () => void;
  onBrowseSmaller: () => void;
}

export function ImageStudioSafetyCallout({ imageSafety, imageBusy, onApplySafe, onBrowseSmaller }: ImageStudioSafetyCalloutProps) {
  const { t } = useTranslation("studio");
  return (
            <div
              className={`callout image-callout ${
                imageSafety.riskLevel === "danger" && !imageSafety.onlyJust ? "error" : "warning"
              }`}
              role="alert"
            >
              <p>
                {imageSafety.cannotRun ? null : <><strong>
                  {imageSafety.onlyJust
                    ? t("picturePages.onlyJustTitle", { defaultValue: "Only just enough memory" })
                    : imageSafety.riskLevel === "danger"
                    ? t("imageStudio.safety.dangerTitle", { defaultValue: "Likely to crash the backend" })
                    : t("imageStudio.safety.warningTitle", { defaultValue: "Heads up — may struggle on this device" })}
                  :
                </strong>{" "}</>}
                {imageSafety.reason}
              </p>
              {imageSafety.modelFootprintGb > 0 && !imageSafety.cardMemoryUnknown ? (
                <p className="muted-text">
                  {t("imageStudio.safety.resourceEstimate", {
                    defaultValue: "Model ≈ {model} · this run peak ≈ {peak} of ~{total} total.",
                    model: formatGb(imageSafety.modelFootprintGb),
                    peak: formatGb(imageSafety.estimatedPeakGb),
                    total: formatGb(imageSafety.deviceMemoryGb),
                  })}
                </p>
              ) : null}
              {imageSafety.suggestion ? (
                <div className="button-row">
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={onApplySafe}
                    disabled={imageBusy}
                    title={t("imageStudio.safety.applyTitle", {
                      defaultValue: "Apply {label}",
                      label: imageSafety.suggestion.label,
                    })}
                  >
                    {t("imageStudio.safety.useSafer", {
                      defaultValue: "Use safer settings ({label})",
                      label: imageSafety.suggestion.label,
                    })}
                  </button>
                </div>
              ) : (
                <div className="button-row">
                  <button
                    className="secondary-button"
                    type="button"
                    onClick={onBrowseSmaller}
                    disabled={imageBusy}
                  >
                    {t("imageStudio.safety.browseSmaller", { defaultValue: "Browse smaller models" })}
                  </button>
                </div>
              )}
            </div>
  );
}
