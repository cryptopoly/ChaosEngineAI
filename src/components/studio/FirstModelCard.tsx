/**
 * A Studio with no model on disk (IMG-17, FS-15): one card with the one next step. It names the model, what its download
 * comes to with the engine it brings, and has the button for it. Where no model runs on this computer it says why and
 * leads to the Models page, and offers no download. What the person must know before the click stands on it: terms to
 * accept, a computer that is slow. A download that did not finish says why.
 */
import { useTranslation } from "react-i18next";
import type { DownloadStatus } from "../../api";
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../../types";
import type { ModelFit } from "../../types/models";
import { mediaDownloadGb } from "../../utils/format";
import { cannotRunHere, emptyPick, onlyJustFits, openingModel } from "../../utils/openingModel";
import { formatGb } from "../RunEstimateStrip";
import { adviceLicenceText } from "./adviceText";
import { DownloadFailure, refusedForTerms, termsPage, type GatedRow } from "./DownloadFailure";
import { EmptyPickNote } from "./EmptyPickNote";
import { engineComesWithText } from "./engineText";

export interface FirstModelRow extends GatedRow {
  id: string;
  name: string;
  link?: string;
  sizeGb?: number | null;
  downloadGb?: number | null;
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
  /** The row's last download, for a page that shows the card again when it failed or was paused. */
  download?: (row: T) => DownloadStatus | undefined;
  disabled?: boolean;
  onDownload: (row: T) => void;
  onOpenModels: () => void;
  onOpenExternalUrl: (url: string) => void;
  onOpenSettings: () => void;
}

export function FirstModelCard<T extends FirstModelRow>({
  kind, rows, jobs, selected, engineLater, download, disabled, onDownload, onOpenModels, onOpenExternalUrl, onOpenSettings,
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
  const modelGb = mediaDownloadGb(row);
  const size = modelGb ? formatGb(tf, modelGb + (gap?.downloadGb ?? 0)) : null;
  const pick = row.advice?.find((item) => jobs.includes(item.job));
  const tight = row.fit?.status === "tight" || onlyJustFits(row.fit);
  const terms = termsPage({ ...row, gated: row.gated || pick?.gated });
  const last = download?.(row);
  const failure = last?.state === "failed" ? last.error ?? "" : null;
  const refused = failure !== null && refusedForTerms(failure, terms !== null);
  const paused = last?.state === "cancelled";
  const lines = [
    pick ? t("picturePages.first.recommended", { defaultValue: "Recommended for this computer." }) : null,
    tight ? t("picturePages.first.tight", { defaultValue: "It runs here with little memory to spare: close large apps first." }) : null,
    pick?.slow || row.fit?.onProcessor ? t("advice.slow", { defaultValue: "It works without a graphics card, but slowly." }) : null,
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
      {terms && !refused ? (
        <p>
          {t("licence.screen.gatedNote", {
            defaultValue: "This model is gated: accept the terms on Hugging Face, then download here with your token (Settings > Providers).",
          })}
        </p>
      ) : null}
      {failure !== null ? (
        <div className="first-model__failure" role="alert">
          <strong>{t("common:actionErrors.download", { defaultValue: "Download failed" })}</strong>
          {failure ? (
            <DownloadFailure
              name={row.name} error={failure} terms={terms} link={row.link ?? `https://huggingface.co/${row.repo}`}
              onOpenExternalUrl={onOpenExternalUrl} onOpenSettings={onOpenSettings}
            />
          ) : null}
        </div>
      ) : null}
      {paused ? (
        <p>
          {t("imageStudio.download.pausedMessage", {
            defaultValue: "{name} is partially downloaded. Resume when you're ready and ChaosEngineAI will continue from the files already on disk.",
            name: row.name,
          })}
        </p>
      ) : null}
      <div className="button-row">
        <button className="primary-button" type="button" disabled={disabled} onClick={() => onDownload(row)}>
          {failure !== null
            ? t("picturePages.unread.retry", { defaultValue: "Try again" })
            : paused
              ? t("imageStudio.download.resume", { defaultValue: "Resume" })
              : t("imageStudio.download.downloadModel", { defaultValue: "Download model" })}
        </button>
        {terms && !refused ? (
          <button className="link-button" type="button" onClick={() => onOpenExternalUrl(terms)}>
            {t("library:imageDiscover.action.openHuggingFace", { defaultValue: "Open on Hugging Face" })}
          </button>
        ) : null}
        <button className="link-button" type="button" onClick={onOpenModels}>
          {t("picturePages.first.others", { defaultValue: "Other models" })}
        </button>
      </div>
    </div>
  );
}
