/**
 * A Studio with no model on disk (IMG-17, FS-15): one card with the one next step. It names the model, what its download
 * comes to with the engine it brings, and has the button for it. Where no model runs on this computer it says why and
 * leads to the Models page, and offers no download.
 */
import { useTranslation } from "react-i18next";
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../../types";
import type { ModelFit } from "../../types/models";
import { cannotRunHere, emptyPick, onlyJustFits, openingModel } from "../../utils/openingModel";
import { formatGb } from "../RunEstimateStrip";
import { adviceLicenceText } from "./adviceText";
import { EmptyPickNote } from "./EmptyPickNote";
import { engineComesWithText } from "./engineText";

export interface FirstModelRow {
  id: string;
  name: string;
  sizeGb?: number | null;
  advice?: ModelAdvicePick[];
  fit?: ModelFit | null;
  engineMissing?: EngineMissing | null;
}

export interface FirstModelCardProps<T extends FirstModelRow> {
  kind: "image" | "video";
  rows: readonly T[];
  jobs: readonly AdviceJob[];
  /** The row the Studio stands on: the recommended one, or one the person came with from the Models page. */
  selected: T | null;
  /** The engine of this row is another one to install, which the page offers once the model is here. */
  engineLater?: (row: T) => boolean;
  disabled?: boolean;
  onDownload: (row: T) => void;
  onOpenModels: () => void;
}

export function FirstModelCard<T extends FirstModelRow>({
  kind, rows, jobs, selected, engineLater, disabled, onDownload, onOpenModels,
}: FirstModelCardProps<T>) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const row = [selected, openingModel(rows, jobs, () => false)].find((item) => item && !cannotRunHere(item)) ?? null;
  const openModels = kind === "image"
    ? t("imageStudio.noModelsCallout.openDiscover", { defaultValue: "Open Image Models" })
    : t("videoStudio.noModelsCallout.openDiscover", { defaultValue: "Open Video Models" });
  if (!row) {
    return (
      <div className="callout image-callout first-model" data-testid="first-model">
        <strong>
          {kind === "image"
            ? t("picturePages.first.noImageModel", { defaultValue: "No image model yet" })
            : t("picturePages.first.noVideoModel", { defaultValue: "No video model yet" })}
        </strong>
        {emptyPick(rows, jobs) ? <EmptyPickNote kind={kind} rows={rows} jobs={jobs} plain /> : null}
        <div className="button-row">
          <button className="primary-button" type="button" onClick={onOpenModels}>{openModels}</button>
        </div>
      </div>
    );
  }
  const gap = row.engineMissing?.installable ? row.engineMissing : null;
  const size = row.sizeGb && row.sizeGb > 0 ? formatGb(tf, row.sizeGb + (gap?.downloadGb ?? 0)) : null;
  const pick = row.advice?.find((item) => jobs.includes(item.job));
  const tight = row.fit?.status === "tight" || onlyJustFits(row.fit);
  const lines = [
    pick ? t("picturePages.first.recommended", { defaultValue: "Recommended for this computer." }) : null,
    tight ? t("picturePages.first.tight", { defaultValue: "It runs here with little memory to spare: close large apps first." }) : null,
    engineComesWithText(gap),
    pick ? adviceLicenceText(tf, pick) : null,
    engineLater?.(row)
      ? t("picturePages.first.engineLater", { defaultValue: "It also needs the GPU runtime: this page offers to install that next." })
      : null,
  ].filter(Boolean);
  return (
    <div className="callout image-callout first-model" data-testid="first-model">
      <strong>
        {kind === "image"
          ? t("picturePages.first.imageModel", { defaultValue: "Your first image model: {name}", name: row.name })
          : t("picturePages.first.videoModel", { defaultValue: "Your first video model: {name}", name: row.name })}
        {size ? ` · ${size}` : ""}
      </strong>
      {lines.length > 0 ? <p>{lines.join(" ")}</p> : null}
      <div className="button-row">
        <button className="primary-button" type="button" disabled={disabled} onClick={() => onDownload(row)}>
          {t("imageStudio.download.downloadModel", { defaultValue: "Download model" })}
        </button>
        <button className="link-button" type="button" onClick={onOpenModels}>
          {t("picturePages.first.others", { defaultValue: "Other models" })}
        </button>
      </div>
    </div>
  );
}
