/**
 * Why a Studio's model did not finish downloading: the backend's reason, or where Hugging Face refused a gated model,
 * what to do about it with the ways there.
 */
import { useTranslation } from "react-i18next";
import { gatedAccessText, isGatedImageAccessError } from "../../utils";
import type { ModelLicence } from "../LicenceChip";

export interface GatedRow {
  repo: string;
  engine?: string | null;
  licence?: ModelLicence | null;
  /** What Hugging Face says of a repo the catalogue has no licence for. */
  gated?: boolean;
}

/** The page where a gated model's terms are accepted, or null for a model that asks for nothing there. The files of a stable-diffusion.cpp build come from an
 * open repo and one part from the gated original, whose page its licence names. */
export function termsPage(row: GatedRow): string | null {
  if (row.licence?.acceptInApp || (!row.licence?.gated && !row.gated)) return null;
  const original = row.licence?.url;
  return row.engine === "sdcpp" && original?.startsWith("https://huggingface.co/") ? original : `https://huggingface.co/${row.repo}`;
}

/** Hugging Face refused this download because of the model's terms. A refusal of an open model has another reason. */
export function refusedForTerms(error: string, gated: boolean): boolean {
  return isGatedImageAccessError(error) || (gated && /refused access/i.test(error));
}

export interface DownloadFailureProps {
  name: string;
  error: string;
  /** Where the terms are accepted (`termsPage`), null for a model that asks for nothing. */
  terms: string | null;
  /** The model's own page, for a refusal the catalogue did not expect. */
  link: string;
  onOpenExternalUrl: (url: string) => void;
  onOpenSettings: () => void;
}

export function DownloadFailure({ name, error, terms, link, onOpenExternalUrl, onOpenSettings }: DownloadFailureProps) {
  const { t } = useTranslation("studio");
  const refused = refusedForTerms(error, terms !== null);
  return (
    <>
      <p className="muted-text">{refused ? gatedAccessText(name) : error.replace(/^Error:\s*/, "")}</p>
      {refused ? (
        <>
          <div className="button-row">
            <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(terms ?? link)}>
              {t("imageStudio.download.huggingFace", { defaultValue: "Hugging Face" })}
            </button>
            <button className="secondary-button" type="button" onClick={onOpenSettings}>
              {t("imageStudio.download.settings", { defaultValue: "Settings" })}
            </button>
          </div>
          <details className="debug-details">
            <summary>{t("imageStudio.download.technicalDetails", { defaultValue: "Technical details" })}</summary>
            <p className="mono-text">{error}</p>
          </details>
        </>
      ) : null}
    </>
  );
}
