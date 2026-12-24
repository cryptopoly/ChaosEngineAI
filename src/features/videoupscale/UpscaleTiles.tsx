/**
 * The Upscale tab's one question (UX declutter phase 4): which upscaler, as one row of tiles: each fast row (Fast,
 * Fast with stronger clean-up) and, where it can run, the quality tier. A fast tile picks that row with the fast tier,
 * the Quality tile picks the quality tier: the same two settings as before. A row that will not fit this computer and
 * a quality tier this computer cannot run get no tile; a note says why. A row not downloaded yet stays as a disabled
 * tile with the download button under the row.
 */
import { useTranslation } from "react-i18next";
import { MfluxEngineBanner } from "../../components/MfluxEngineBanner";
import { FitBadge } from "../../components/models/FitBadge";
import { readFit } from "../../components/models/fit";
import type { UseMfluxInstallReturn } from "../../hooks/useMfluxInstall";
import type { VideoUpscaleAddonModel, VideoUpscaleModel, VideoUpscaleQualityModel, VideoUpscaleQualityStatus } from "../../api/videoUpscale";
import { UpscaleQualityDetails, qualityNotOffered } from "./UpscaleQualityTier";
import { qualityOption, type UpscaleTier } from "./upscaleLogic";
import { upscalerText } from "./upscalerText";

export interface UpscaleTilesProps {
  models: VideoUpscaleModel[];
  modelId: string | null;
  tier: UpscaleTier;
  /** The quality row and its add-on status, where the backend lists one for this computer. */
  quality: VideoUpscaleQualityModel | null;
  qualityStatus: VideoUpscaleQualityStatus | null;
  qualityRequestError: string | null;
  /** Fast rows not downloaded yet, offered as one download while no install runs. */
  missing: string[];
  installRunning: boolean;
  /** Large optional models not downloaded yet (SeedVR2), each with its own button. */
  optionalDownloads?: VideoUpscaleAddonModel[];
  /** The optional models run on the mflux engine: while it is missing, its install is offered in their place. */
  mfluxReady?: boolean;
  mflux?: UseMfluxInstallReturn;
  onDownloadOptional?: (id: string) => void;
  onFast: (id: string) => void;
  onQuality: () => void;
  onDownloadMissing: () => void;
  onInstallQuality: () => void;
  onCancelQualityInstall: () => void;
}

export function UpscaleTiles({
  models, modelId, tier, quality, qualityStatus, qualityRequestError, missing, installRunning,
  optionalDownloads = [], mfluxReady = true, mflux, onDownloadOptional,
  onFast, onQuality, onDownloadMissing, onInstallQuality, onCancelQualityInstall,
}: UpscaleTilesProps) {
  const { t } = useTranslation("studio");
  const label = t("videoUpscale.qualityTier.label", { defaultValue: "Upscaler" });
  const offered = models.filter((model) => qualityOption(model).verdict !== "wont-fit");
  const tooBig = models.filter((model) => qualityOption(model).verdict === "wont-fit");
  const qualityOffered = Boolean(quality && qualityStatus && quality.qualityFit.offered);
  const qualityChosen = tier === "quality" && qualityOffered;
  const notOffered = quality ? qualityNotOffered(quality, t) : null;
  const selected = models.find((model) => model.id === modelId) ?? null;
  const notes = selected ? upscalerText(selected, t).notes : null;

  return (
    <div className="control-stack video-upscale-tiles">
      <span className="eyebrow">{label}</span>
      <div className="image-pill-row" role="radiogroup" aria-label={label}>
        {offered.map((model) => {
          const option = qualityOption(model);
          const checked = !qualityChosen && modelId === model.id;
          const text = upscalerText(model, t);
          const fit = readFit(model.fit);
          return (
            <button
              key={model.id}
              type="button"
              role="radio"
              aria-checked={checked}
              className={`pill-button${checked ? " active" : ""}`}
              disabled={!option.installed}
              title={fit?.reason || undefined}
              onClick={() => onFast(model.id)}
            >
              <strong>{text.label}</strong>
              <span>{model.name}</span>
              {text.speed ? <span>{text.speed}</span> : null}
              <FitBadge fit={fit} />
              {!option.installed ? <span>{t("videoUpscale.quality.notInstalled", { defaultValue: "Not downloaded yet" })}</span> : null}
            </button>
          );
        })}
        {qualityOffered && quality ? (
          <button
            type="button"
            role="radio"
            aria-checked={qualityChosen}
            className={`pill-button${qualityChosen ? " active" : ""}`}
            onClick={onQuality}
          >
            <strong>{t("videoUpscale.qualityTier.quality", { defaultValue: "Quality" })}</strong>
            <span>{quality.name}</span>
            <span>{t("videoUpscale.qualityTier.qualityHint", { defaultValue: "Sharper, with new detail. Slow; NVIDIA only." })}</span>
          </button>
        ) : null}
      </div>
      {tooBig.map((model) => (
        <p key={model.id} className="muted-text">
          {t("videoUpscale.quality.notOffered", {
            defaultValue: "{label} is not offered: it needs more graphics memory than this computer has.",
            label: upscalerText(model, t).label,
          })}
        </p>
      ))}
      {notOffered ? <p className="muted-text">{notOffered}</p> : null}

      {qualityChosen && quality && qualityStatus ? (
        <UpscaleQualityDetails
          row={quality}
          status={qualityStatus}
          requestError={qualityRequestError}
          onInstall={onInstallQuality}
          onCancelInstall={onCancelQualityInstall}
        />
      ) : (
        <>
          {notes ? <p className="muted-text">{notes}</p> : null}
          {optionalDownloads.map((model) => (
            <div key={model.id} className="control-stack">
              {mfluxReady ? (
                <div className="button-row">
                  <button type="button" className="secondary-button" disabled={installRunning}
                    onClick={() => onDownloadOptional?.(model.id)}>
                    {t("videoUpscale.quality.downloadOptional", {
                      defaultValue: "Download {label} ({size} GB)", label: upscalerText(model, t).label, size: (model.downloadMb / 1000).toFixed(1),
                    })}
                  </button>
                </div>
              ) : (
                <>
                  <strong>{upscalerText(model, t).label}</strong>
                  {mflux ? <MfluxEngineBanner modelNeedsMflux install={mflux} /> : null}
                </>
              )}
            </div>
          ))}
          {missing.length > 0 && !installRunning ? (
            <div className="button-row">
              <button type="button" className="secondary-button" onClick={onDownloadMissing}>
                {t("videoUpscale.quality.downloadMissing", { defaultValue: "Download the missing models" })}
              </button>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
