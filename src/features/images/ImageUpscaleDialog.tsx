/** Upscale a picture 2x or 4x: which picture, how large, and the upscaler's download when it is not here yet. */
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { EngineMissingNotice } from "../../components/EngineMissingNotice";
import { InputImagePicker } from "../../components/InputImagePicker";
import { LicenceChip } from "../../components/LicenceChip";
import { sdcppReasonText } from "../../components/studio/engineText";
import type { ImageUpscale } from "../../hooks/useImageUpscale";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import type { ImageOutputArtifact } from "../../types";
import { downloadProgressLabel } from "../../utils";
import { canUpscale, tooLargeFor, UPSCALE_SCALES, upscaledSize, upscaleSourceOf } from "../image/upscaleLogic";

export interface ImageUpscaleDialogProps {
  upscale: ImageUpscale;
  gallery: ImageOutputArtifact[];
  imageBusy: boolean;
  onDownload: (repo: string) => void;
  onCancelDownload: (repo: string) => void;
  onOpenExternalUrl: (url: string) => void;
}

export function ImageUpscaleDialog(props: ImageUpscaleDialogProps) {
  return props.upscale.open ? <OpenDialog {...props} /> : null;
}

function OpenDialog({ upscale, gallery, imageBusy, onDownload, onCancelDownload, onOpenExternalUrl }: ImageUpscaleDialogProps) {
  const { t } = useTranslation("studio");
  const dialog = useRef<HTMLDivElement>(null);
  useDialogFocus(dialog, { onEscape: upscale.closeUpscale });
  const [scale, setScale] = useState<number>(2);
  const { source, status, statusError, download } = upscale;
  const engineGap = status?.engineMissing;

  const title = t("imageUpscale.title", { defaultValue: "Upscale an image" });
  const size = upscaledSize(source, scale);
  const tooLarge = status ? tooLargeFor(source, scale, status) : false;
  const downloading = download?.state === "downloading";
  const ready = Boolean(status?.installed && status.engineAvailable);

  return (
    <div className="modal-overlay" onMouseDown={(event) => event.target === event.currentTarget && upscale.closeUpscale()}>
      <div ref={dialog} className="modal-content" role="dialog" aria-modal="true" aria-label={title}>
        <div className="modal-header">
          <h3>{title}</h3>
          <p>{t("imageUpscale.intro", { defaultValue: "Makes a larger, sharper copy and saves it to the Gallery. The original stays as it is." })}</p>
        </div>
        <div className="modal-body control-stack">
          <InputImagePicker
            label={t("imageUpscale.source", { defaultValue: "Image" })}
            images={source ? [source] : []}
            max={1}
            gallery={gallery.filter(canUpscale)}
            onChange={(next) => {
              const picked = next[0];
              const saved = picked ? gallery.find((artifact) => artifact.imagePath === picked.path) : undefined;
              upscale.setSource(saved ? upscaleSourceOf(saved) : picked ?? null);
            }}
          />
          <div className="control-stack" role="group" aria-label={t("imageUpscale.size", { defaultValue: "Size" })}>
            <span className="eyebrow">{t("imageUpscale.size", { defaultValue: "Size" })}</span>
            <div className="image-pill-row">
              {UPSCALE_SCALES.map((choice) => (
                <button
                  key={choice}
                  type="button"
                  className={choice === scale ? "primary-button" : "secondary-button"}
                  aria-pressed={choice === scale}
                  onClick={() => setScale(choice)}
                >
                  {choice}x
                </button>
              ))}
            </div>
            {size ? (
              <p className={tooLarge ? "error-text" : "muted-text"}>
                {tooLarge
                  ? t("imageUpscale.tooLarge", {
                      defaultValue: "{width} x {height} is too large. The limit is {limit} megapixels and {side} pixels a side. Pick a smaller size or image.",
                      width: String(size.width),
                      height: String(size.height),
                      limit: Math.floor((status?.maxOutputPixels ?? 0) / 1e6),
                      side: String(status?.maxOutputSide ?? 0),
                    })
                  : t("imageUpscale.result", {
                      defaultValue: "The result will be {width} x {height} pixels.",
                      width: String(size.width),
                      height: String(size.height),
                    })}
              </p>
            ) : null}
          </div>
          {statusError ? <p className="error-text">{statusError}</p> : null}
          {status && !status.engineAvailable ? (
            <>
              <EngineMissingNotice
                gap={engineGap}
                text={engineGap?.installable
                  ? t("imageUpscale.engineMissing", {
                      engine: engineGap.name,
                      defaultValue: "Upscaling runs on the {engine} engine, which is not installed yet.",
                    })
                  : t("imageUpscale.engineNoBuild", {
                      engine: engineGap?.name,
                      reason: sdcppReasonText(engineGap?.reasonCode),
                      defaultValue: "Upscaling runs on {engine}, which the app cannot install on this computer. {reason}",
                    })}
              />
              {status.engineReason && !engineGap?.installable ? (
                <Disclosure id="upscale-engine-reason" title={t("imageUpscale.engineDetails", { defaultValue: "Details" })}>
                  <p className="muted-text">{status.engineReason}</p>
                </Disclosure>
              ) : null}
            </>
          ) : null}
          {/* The download cannot help while the engine is missing: it is offered once the engine is there. */}
          {status && status.engineAvailable && !status.installed ? (
            <div className="callout">
              <p>
                {t("imageUpscale.needsModel", {
                  defaultValue: "Upscaling uses {name}, a separate model. It downloads once ({size} GB).",
                  name: status.model.name,
                  size: status.model.sizeGb,
                })}
              </p>
              {status.model.licence ? (
                <div className="button-row">
                  <LicenceChip licence={status.model.licence} onOpen={() => onOpenExternalUrl(status.model.link)} />
                </div>
              ) : null}
              {downloading ? <p className="muted-text" role="status">{downloadProgressLabel(download)}</p> : null}
              {download?.state === "failed" && download.error ? <p className="error-text">{download.error}</p> : null}
              <div className="button-row">
                {downloading ? (
                  <button type="button" className="secondary-button" onClick={() => onCancelDownload(status.model.repo)}>
                    {t("imageUpscale.pause", { defaultValue: "Pause" })}
                  </button>
                ) : (
                  <button type="button" className="primary-button" onClick={() => onDownload(status.model.repo)}>
                    {download?.state === "cancelled"
                      ? t("imageUpscale.resume", { defaultValue: "Resume download" })
                      : t("imageUpscale.download", { defaultValue: "Download" })}
                  </button>
                )}
              </div>
            </div>
          ) : null}
        </div>
        <div className="modal-footer">
          <button type="button" className="secondary-button" onClick={upscale.closeUpscale}>
            {t("imageUpscale.close", { defaultValue: "Close" })}
          </button>
          <button
            type="button"
            className="primary-button"
            disabled={!source || !ready || tooLarge || imageBusy}
            onClick={() => void upscale.startUpscale(scale)}
          >
            {t("imageUpscale.start", { defaultValue: "Upscale" })}
          </button>
        </div>
      </div>
    </div>
  );
}
