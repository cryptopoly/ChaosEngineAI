/**
 * Image Studio, Expert: one line saying which settings are recommended for this computer and are not in use
 * yet, with one button to use them. It replaces the box that listed every recommended value beside the same
 * inputs (D0175): the inputs are shown once, and the recommendation is a hint above them.
 */
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { formatRecommendationRow, type RecommendedSettingsPanelProps } from "../../components/RecommendedSettingsPanel";
import { applyRecommendationRows, type RecommendationAppliers, type RecommendationRow } from "../../components/recommendedSettings";
import { SUMMARY_SEPARATOR } from "../../components/studioSummary";
import type { RecommendedSettings } from "../../types/recommendations";

export interface ImageStudioRecommendedProps {
  recommendation: RecommendedSettings | null | undefined;
  /** The rows the Studio can apply (`recommendationRows`), each marked in use or not. */
  rows: readonly RecommendationRow[];
  appliers: RecommendationAppliers;
  labelFor?: RecommendedSettingsPanelProps["labelFor"];
  disabled?: boolean;
}

export function ImageStudioRecommended({ recommendation, rows, appliers, labelFor, disabled = false }: ImageStudioRecommendedProps) {
  const { t } = useTranslation("studio");
  if (!recommendation || rows.length === 0) return null;
  const pending = rows.filter((row) => !row.inUse);
  const measured = rows.every((row) => row.basis === "measured");
  const describe = (row: RecommendationRow): string => {
    const { label, value } = formatRecommendationRow(row, t as unknown as TFunction, labelFor);
    return t("studioKit.summary.labelValue", { defaultValue: "{label} {value}", label, value });
  };
  const reasons = pending.map((row) => row.reason).filter(Boolean).join(" ");

  return (
    <div className="image-studio__recommended" data-pending={pending.length}>
      <p className="muted-text" title={reasons || undefined}>
        {pending.length === 0
          ? t("imageStudio.recommended.inUse", { defaultValue: "These are the settings recommended for this computer." })
          : t("imageStudio.recommended.hint", {
              defaultValue: "Recommended for this computer: {settings}",
              settings: pending.map(describe).join(SUMMARY_SEPARATOR),
            })}{" "}
        <span
          className={measured ? "badge success" : "badge muted"}
          title={
            measured
              ? t("recommended.measuredTitle", {
                  defaultValue: "Timed on {machine}.",
                  machine: recommendation.measuredOn ?? recommendation.hardwareLabel ?? recommendation.hardwareBucket,
                })
              : t("recommended.estimatedTitle", {
                  defaultValue: "From the model card, upstream documentation or a similar machine; not timed on this hardware.",
                })
          }
        >
          {measured ? t("recommended.measured", { defaultValue: "Measured" }) : t("recommended.estimated", { defaultValue: "Estimated" })}
        </span>
      </p>
      {pending.length > 0 ? (
        <button className="secondary-button" type="button" disabled={disabled} onClick={() => applyRecommendationRows(pending, appliers)}>
          {t("recommended.applyAll", { defaultValue: "Apply recommended" })}
        </button>
      ) : null}
    </div>
  );
}
