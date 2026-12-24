/**
 * Image Studio: what to do about a selected model that is not on disk yet. Shows the download's state
 * (not installed, downloading, paused, failed, complete) with the matching buttons. Moved out of
 * ImageStudioTab unchanged.
 */
import { useTranslation } from "react-i18next";
import type { DownloadStatus } from "../../api";
import { engineBlockedText, engineComesWithText } from "../../components/studio/engineText";
import type { ImageModelVariant } from "../../types";
import { downloadProgressLabel, formatImageAccessError, imageDownloadRepo, isGatedImageAccessError } from "../../utils";

export interface ImageStudioDownloadCalloutProps {
  selectedImageVariant: ImageModelVariant;
  selectedImageDownload: DownloadStatus | undefined;
  onImageDownload: (repo: string, modelId?: string) => void;
  onCancelImageDownload: (repo: string) => void;
  onDeleteImageDownload: (repo: string, modelId?: string) => void;
  onOpenExternalUrl: (url: string) => void;
  onOpenSettings: () => void;
}

export function ImageStudioDownloadCallout({
  selectedImageVariant,
  selectedImageDownload,
  onImageDownload,
  onCancelImageDownload,
  onDeleteImageDownload,
  onOpenExternalUrl,
  onOpenSettings,
}: ImageStudioDownloadCalloutProps) {
  const { t } = useTranslation("studio");
  const selectedImageDownloadPaused = selectedImageDownload?.state === "cancelled";
  const selectedImageDownloadComplete = selectedImageDownload?.state === "completed";
  const selectedImageDownloadFailed = selectedImageDownload?.state === "failed";
  const selectedImageFriendlyDownloadError = formatImageAccessError(selectedImageDownload?.error, selectedImageVariant);
  const selectedImageNeedsGatedAccess = isGatedImageAccessError(selectedImageDownload?.error);
  // An engine that cannot be installed here: the download would be of no use, and the notice above says why (M1).
  const blocked = engineBlockedText(selectedImageVariant.engineMissing);
  const comesWith = engineComesWithText(selectedImageVariant.engineMissing);
  const startDownload = () => onImageDownload(imageDownloadRepo(selectedImageVariant), selectedImageVariant.id);
  return (
            <div className="callout image-callout">
              <p>
                {selectedImageDownloadFailed
                  ? t("imageStudio.download.failedMessage", {
                      defaultValue:
                        "{name} did not finish downloading correctly. ChaosEngineAI only found a partial local snapshot, so it cannot load the real image pipeline yet.",
                      name: selectedImageVariant.name,
                    })
                  : selectedImageDownloadPaused
                  ? t("imageStudio.download.pausedMessage", {
                      defaultValue:
                        "{name} is partially downloaded. Resume when you're ready and ChaosEngineAI will continue from the files already on disk.",
                      name: selectedImageVariant.name,
                    })
                  : selectedImageDownloadComplete
                  ? t("imageStudio.download.completeMessage", {
                      defaultValue:
                        "{name} finished downloading. The installed-model scan will refresh automatically.",
                      name: selectedImageVariant.name,
                    })
                  : selectedImageDownload?.state === "downloading"
                  ? t("picturePages.first.downloading", {
                      defaultValue: "{name} is downloading. You can write your prompt meanwhile.",
                      name: selectedImageVariant.name,
                    })
                  : t("imageStudio.download.notInstalledMessage", {
                      defaultValue: "{name} is not installed yet.",
                      name: selectedImageVariant.name,
                    })}
                {comesWith && !selectedImageDownloadComplete ? ` ${comesWith}` : ""}
              </p>
              {selectedImageDownloadFailed && selectedImageDownload?.error ? (
                <>
                  <p className="muted-text">{selectedImageFriendlyDownloadError}</p>
                  {selectedImageNeedsGatedAccess ? (
                    <div className="button-row">
                      <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(selectedImageVariant.link)}>
                        {t("imageStudio.download.huggingFace", { defaultValue: "Hugging Face" })}
                      </button>
                      <button className="secondary-button" type="button" onClick={() => onOpenSettings()}>
                        {t("imageStudio.download.settings", { defaultValue: "Settings" })}
                      </button>
                    </div>
                  ) : null}
                  {selectedImageFriendlyDownloadError !== selectedImageDownload.error ? (
                    <details className="debug-details">
                      <summary>{t("imageStudio.download.technicalDetails", { defaultValue: "Technical details" })}</summary>
                      <p className="mono-text">{selectedImageDownload.error}</p>
                    </details>
                  ) : null}
                </>
              ) : null}
              <div className="button-row">
                {selectedImageDownload?.state === "downloading" ? (
                  <>
                    <span className="badge accent">{downloadProgressLabel(selectedImageDownload)}</span>
                    <button className="secondary-button" type="button" onClick={() => onCancelImageDownload(imageDownloadRepo(selectedImageVariant))}>
                      {t("imageStudio.download.pause", { defaultValue: "Pause" })}
                    </button>
                    <button className="secondary-button danger-button" type="button" onClick={() => onDeleteImageDownload(imageDownloadRepo(selectedImageVariant), selectedImageVariant.id)}>
                      {t("imageStudio.download.cancel", { defaultValue: "Cancel" })}
                    </button>
                  </>
                ) : selectedImageDownloadPaused ? (
                  <>
                    <span className="badge warning">{downloadProgressLabel(selectedImageDownload)}</span>
                    <button className="secondary-button" type="button" disabled={Boolean(blocked)} title={blocked ?? undefined} onClick={startDownload}>
                      {t("imageStudio.download.resume", { defaultValue: "Resume" })}
                    </button>
                    <button className="secondary-button danger-button" type="button" onClick={() => onDeleteImageDownload(imageDownloadRepo(selectedImageVariant), selectedImageVariant.id)}>
                      {t("imageStudio.download.delete", { defaultValue: "Delete" })}
                    </button>
                  </>
                ) : selectedImageDownloadFailed ? (
                  <>
                    <button className="secondary-button" type="button" disabled={Boolean(blocked)} title={blocked ?? undefined} onClick={startDownload}>
                      {t("imageStudio.download.retry", { defaultValue: "Retry download" })}
                    </button>
                    <button className="secondary-button danger-button" type="button" onClick={() => onDeleteImageDownload(imageDownloadRepo(selectedImageVariant), selectedImageVariant.id)}>
                      {t("imageStudio.download.delete", { defaultValue: "Delete" })}
                    </button>
                  </>
                ) : selectedImageDownloadComplete ? (
                  <span className="badge success">{t("imageStudio.download.complete", { defaultValue: "Download complete" })}</span>
                ) : (
                  <>
                    <button className="secondary-button" type="button" disabled={Boolean(blocked)} title={blocked ?? undefined} onClick={startDownload}>
                      {t("imageStudio.download.downloadModel", { defaultValue: "Download model" })}
                    </button>
                    {selectedImageVariant.hasLocalData ? (
                      <button className="secondary-button danger-button" type="button" onClick={() => onDeleteImageDownload(imageDownloadRepo(selectedImageVariant), selectedImageVariant.id)}>
                        {t("imageStudio.download.delete", { defaultValue: "Delete" })}
                      </button>
                    ) : null}
                  </>
                )}
                <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(selectedImageVariant.link)}>
                  {t("imageStudio.download.huggingFace", { defaultValue: "Hugging Face" })}
                </button>
              </div>
            </div>
  );
}
