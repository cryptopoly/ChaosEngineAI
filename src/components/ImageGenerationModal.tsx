import { useId, useRef } from "react";
import { useTranslation } from "react-i18next";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { HiddenRunReady, useHideableRun } from "./HiddenRun";
import { LiveProgress, type LiveProgressPhase } from "./LiveProgress";
import { OutputImage } from "./OutputImage";
import { number, findImageVariantById, formatImageTimestamp, formatImageAccessError, isGatedImageAccessError } from "../utils";
import { useOwnRunProgress } from "../hooks/useOwnRunProgress";
import type { ImageModelFamily, ImageModelVariant, ImageOutputArtifact, TabId } from "../types";

export interface ImageGenerationRunInfo {
  modelName: string;
  prompt: string;
  batchSize: number;
  steps: number;
  needsPipelineLoad: boolean;
  /** An upscale of an existing picture, not a generation: other words, and tiles instead of steps. */
  upscale?: boolean;
  /** The page's own id of the run, which the backend may name in its progress. */
  runId?: string;
  /** The same run again, with the settings it was started with; without it a failure has no Try again. */
  retry?: () => void;
}

export interface ImageGenerationModalProps {
  showImageGenerationModal: boolean;
  imageBusy: boolean;
  imageGenerationStartedAt: number | null;
  imageGenerationError: string | null;
  imageGenerationCancelled: boolean;
  imageGenerationCancelling: boolean;
  /** After a cancel: a model is still loaded (the runtime reports one; sd.cpp runs keep none). */
  modelStillLoaded?: boolean;
  imageGenerationArtifacts: ImageOutputArtifact[];
  selectedImageGenerationArtifact: ImageOutputArtifact | null;
  imageGenerationRunInfo: ImageGenerationRunInfo | null;
  imageCatalog: ImageModelFamily[];
  imageSteps: number;
  selectedImageVariant: ImageModelVariant | null;
  onShowImageGenerationModalChange: (show: boolean) => void;
  onSelectedImageGenerationArtifactIdChange: (id: string) => void;
  onActiveTabChange: (tab: TabId) => void;
  onUseSameSettings: (artifact: ImageOutputArtifact, closeModal: boolean) => void;
  onVarySeed: (artifact: ImageOutputArtifact) => void;
  onOpenExternalUrl: (url: string) => void;
  onRevealPath: (path: string) => void;
  onDeleteArtifact: (artifactId: string) => void;
  onCancelGeneration: () => void;
}

export function ImageGenerationModal({
  showImageGenerationModal,
  imageBusy: pageBusy,
  imageGenerationStartedAt,
  imageGenerationError,
  imageGenerationCancelled,
  imageGenerationCancelling,
  modelStillLoaded = false,
  imageGenerationArtifacts,
  selectedImageGenerationArtifact,
  imageGenerationRunInfo,
  imageCatalog,
  imageSteps,
  selectedImageVariant,
  onShowImageGenerationModalChange,
  onSelectedImageGenerationArtifactIdChange,
  onActiveTabChange,
  onUseSameSettings,
  onVarySeed,
  onOpenExternalUrl,
  onRevealPath,
  onDeleteArtifact,
  onCancelGeneration,
}: ImageGenerationModalProps) {
  const { t } = useTranslation("studio");
  // With the dialog hidden an install or an unload may run too: that is not this run.
  const imageBusy = pageBusy && imageGenerationStartedAt !== null;
  // Hook ordering rule: react requires hooks to run in the same order on every
  // render, so we always invoke ``useOwnRunProgress`` even when the modal
  // is hidden. The hook itself short-circuits while no run is on.
  const realProgress = useOwnRunProgress("image", imageBusy ? imageGenerationStartedAt : null, imageGenerationRunInfo?.runId ?? null);

  const dialogRef = useRef<HTMLDivElement>(null);
  const close = () => onShowImageGenerationModalChange(false);
  const { hidden, hide, open, render: renderHidden } = useHideableRun("image", {
    show: showImageGenerationModal,
    busy: imageBusy,
    startedAt: imageGenerationStartedAt,
    ended: Boolean(imageGenerationError) || imageGenerationCancelled,
    result: imageGenerationArtifacts.length > 0,
    onClose: close,
    dialog: dialogRef,
  });

  // A dialog to assistive tech, with focus kept in it; Escape hides it while the run goes on and closes it after (B0251, M9).
  const titleId = useId();
  useDialogFocus(dialogRef, { active: showImageGenerationModal && !hidden, onEscape: imageBusy ? hide : close });

  const ready = <HiddenRunReady kind="image">{t("image.modal.imageReady", { defaultValue: "Image ready" })}</HiddenRunReady>;
  if (!showImageGenerationModal) {
    return ready;
  }

  const activeArtifact = selectedImageGenerationArtifact;
  const runInfo = imageGenerationRunInfo;
  const activeArtifactVariant = activeArtifact ? findImageVariantById(imageCatalog, activeArtifact.modelId) : null;
  const activeArtifactRuntimeNote = formatImageAccessError(activeArtifact?.runtimeNote, activeArtifactVariant);
  const activeArtifactNeedsGatedAccess = isGatedImageAccessError(activeArtifact?.runtimeNote);
  const steps = runInfo?.steps ?? imageSteps;
  const batch = runInfo?.batchSize ?? 1;
  // Estimates are now a *fallback* — when the backend tracker is publishing
  // step counts, LiveProgress drives the bar from the real step / total. The
  // estimates still anchor the per-phase widths for the proportional fill so
  // diffusion doesn't visually consume the whole bar in one go.
  const diffuseEstimate = Math.max(30, Math.round(steps * 3 * batch));
  // Phase IDs are the same strings the backend ProgressTracker publishes
  // (loading / encoding / diffusing / decoding / saving) so LiveProgress can
  // match them up with the real-time signal. Keep the labels human-friendly.
  const upscaling = Boolean(runInfo?.upscale);
  const runningTitle = imageGenerationCancelling
    ? t("image.modal.cancelling", { defaultValue: "Cancelling..." })
    : upscaling
      ? t("imageUpscale.running", { defaultValue: "Upscaling image" })
      : t("image.modal.generating", { defaultValue: "Generating image" });
  const imagePhases: LiveProgressPhase[] = upscaling ? [
    { id: "loading", label: t("image.modal.phaseLoading", { defaultValue: "Loading model into memory" }), estimatedSeconds: 10 },
    { id: "diffusing", label: t("imageUpscale.phaseTiles", { defaultValue: "Upscaling tile by tile" }), estimatedSeconds: 60 },
    { id: "saving", label: t("image.modal.phaseSaving", { defaultValue: "Saving to output gallery" }), estimatedSeconds: 3 },
  ] : [
    ...(runInfo?.needsPipelineLoad
      ? [{ id: "loading", label: t("image.modal.phaseLoading", { defaultValue: "Loading model into memory" }), estimatedSeconds: 30 }]
      : []),
    { id: "encoding", label: t("image.modal.phaseEncoding", { defaultValue: "Encoding prompt" }), estimatedSeconds: 5 },
    {
      id: "diffusing",
      label: t("image.modal.phaseDiffusing", {
        count: batch,
        defaultValue: "Diffusing {count, plural, one {# image} other {# images}}",
      }),
      estimatedSeconds: diffuseEstimate,
    },
    { id: "decoding", label: t("image.modal.phaseDecoding", { defaultValue: "Decoding pixels" }), estimatedSeconds: 8 },
    { id: "saving", label: t("image.modal.phaseSaving", { defaultValue: "Saving to output gallery" }), estimatedSeconds: 3 },
  ];

  const title = imageBusy
    ? runningTitle
    : imageGenerationCancelled
      ? upscaling
        ? t("imageUpscale.cancelled", { defaultValue: "Upscale cancelled" })
        : t("image.modal.cancelled", { defaultValue: "Image generation cancelled" })
      : imageGenerationError
        ? upscaling
          ? t("imageUpscale.failed", { defaultValue: "Upscale failed" })
          : t("image.modal.failed", { defaultValue: "Image generation failed" })
        : imageGenerationArtifacts.length > 1
          ? t("image.modal.imagesReady", { defaultValue: "Images ready" })
          : t("image.modal.imageReady", { defaultValue: "Image ready" });

  // Everything but a finished result is the same in the dialog and, while that is hidden, on the page.
  const running = imageBusy ? (
    <LiveProgress
      title={runningTitle}
      subtitle={runInfo?.modelName ?? selectedImageVariant?.name ?? undefined}
      startedAt={imageGenerationStartedAt}
      accent="image"
      phases={imagePhases}
      realProgress={realProgress}
    />
  ) : imageGenerationCancelled ? (
    <div className="callout">
      <p>
        {upscaling
          ? t("imageUpscale.cancelledBody", { defaultValue: "You cancelled this upscale. No image was saved." })
          : t("image.modal.cancelledBody", { defaultValue: "You cancelled this generation. No image was saved." })}
      </p>
      {modelStillLoaded ? (
        <p className="muted-text">
          {t("image.modal.modelStillLoaded", {
            defaultValue: "The model is still loaded — next Generate will start without the cold-start wait.",
          })}
        </p>
      ) : null}
    </div>
  ) : imageGenerationError ? (
    // FU-478: the header already says "Image generation failed", and the backend sentence names the cause
    // and the way out (download, install, a smaller size); a generic "adjust the prompt" hint misled.
    <div className="callout error" role="alert">
      <p>{imageGenerationError}</p>
    </div>
  ) : null;
  const buttons = imageBusy ? (
    <>
      <button className="secondary-button" type="button" onClick={hidden ? open : hide}>
        {hidden
          ? t("image.modal.showProgress", { defaultValue: "Show progress" })
          : t("image.modal.hide", { defaultValue: "Hide" })}
      </button>
      <button
        className="secondary-button danger-button"
        type="button"
        onClick={onCancelGeneration}
        disabled={imageGenerationCancelling}
      >
        {imageGenerationCancelling
          ? t("image.modal.cancelling", { defaultValue: "Cancelling..." })
          : upscaling
            ? t("imageUpscale.cancel", { defaultValue: "Cancel upscale" })
            : t("image.modal.cancelGeneration", { defaultValue: "Cancel generation" })}
      </button>
    </>
  ) : (
    <>
      {imageGenerationError && !imageGenerationCancelled && runInfo?.retry ? (
        <button className="secondary-button" type="button" onClick={runInfo.retry} disabled={pageBusy}>
          {t("image.modal.tryAgain", { defaultValue: "Try again" })}
        </button>
      ) : null}
      <button className="primary-button" type="button" onClick={close}>
        {imageGenerationError || imageGenerationCancelled
          ? t("image.modal.close", { defaultValue: "Close" })
          : t("image.modal.done", { defaultValue: "Done" })}
      </button>
    </>
  );

  if (hidden) {
    return (
      <>
        {ready}
        {running && renderHidden(
          <>
            {imageBusy ? null : <strong>{title}</strong>}
            {running}
            <div className="button-row">{buttons}</div>
          </>,
        )}
      </>
    );
  }

  return (
    <div className="modal-overlay image-result-modal">
      <div ref={dialogRef} className="modal-content" role="dialog" aria-modal="true" aria-labelledby={titleId} onClick={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <h3 id={titleId}>{title}</h3>
          {!imageBusy && !imageGenerationError && !imageGenerationCancelled && activeArtifact ? (
            <p>
              {activeArtifact.modelName} · {formatImageTimestamp(activeArtifact.createdAt)}
            </p>
          ) : null}
        </div>
        <div className="modal-body">
          {running ?? (activeArtifact ? (
            <div className="image-generation-result">
              <div className="image-generation-preview-shell">
                <OutputImage src={activeArtifact.previewUrl} alt={activeArtifact.prompt} className="image-generation-preview" large />
                {imageGenerationArtifacts.length > 1 ? (
                  <div className="image-generation-thumb-strip">
                    {imageGenerationArtifacts.map((artifact) => (
                      <button
                        key={artifact.artifactId}
                        className={`image-generation-thumb${artifact.artifactId === activeArtifact.artifactId ? " active" : ""}`}
                        type="button"
                        onClick={() => onSelectedImageGenerationArtifactIdChange(artifact.artifactId)}
                      >
                        <OutputImage src={artifact.previewUrl} alt={artifact.prompt} />
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
              <div className="image-generation-info">
                <div className="chip-row">
                  <span className="badge success">{t("image.modal.savedToGallery", { defaultValue: "Saved to Gallery" })}</span>
                  {activeArtifact.runtimeLabel ? <span className="badge subtle">{activeArtifact.runtimeLabel}</span> : null}
                </div>
                <div>
                  <h3>{activeArtifact.modelName}</h3>
                  <p className="image-output-prompt">{activeArtifact.prompt}</p>
                  {activeArtifact.runtimeNote ? <p className="muted-text">{activeArtifactRuntimeNote}</p> : null}
                </div>
                {activeArtifactNeedsGatedAccess && activeArtifactVariant ? (
                  <div className="button-row">
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => void onOpenExternalUrl(activeArtifactVariant.link)}
                    >
                      Hugging Face
                    </button>
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => {
                        onShowImageGenerationModalChange(false);
                        onActiveTabChange("settings");
                      }}
                    >
                      {t("image.modal.settings", { defaultValue: "Settings" })}
                    </button>
                  </div>
                ) : null}
                <div className="image-output-meta">
                  <span>{activeArtifact.width} x {activeArtifact.height}</span>
                  {activeArtifact.upscale ? (
                    <span>
                      {t("imageUpscale.madeFrom", {
                        defaultValue: "{scale}x of {width} x {height}",
                        scale: activeArtifact.upscale.scale,
                        width: String(activeArtifact.upscale.sourceWidth),
                        height: String(activeArtifact.upscale.sourceHeight),
                      })}
                    </span>
                  ) : (
                    <>
                      <span>{t("image.modal.stepsCount", { count: activeArtifact.steps, defaultValue: "{count, plural, one {# step} other {# steps}}" })}</span>
                      {/* 1 or less is no guidance: the model ignores it (M19). */}
                      {activeArtifact.guidance > 1 ? <span>CFG {activeArtifact.guidance}</span> : null}
                      <span>{t("image.modal.seedValue", { seed: activeArtifact.seed, defaultValue: "Seed {seed}" })}</span>
                    </>
                  )}
                  <span>{number(activeArtifact.durationSeconds)}s</span>
                </div>
                {imageGenerationArtifacts.length > 1 ? (
                  <p className="muted-text">
                    {t("image.modal.generatedCount", {
                      count: imageGenerationArtifacts.length,
                      defaultValue: "Generated {count} images in this run. Click a thumbnail to inspect a different result.",
                    })}
                  </p>
                ) : null}
                {activeArtifact.upscale ? null : (
                  <div className="button-row">
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => onUseSameSettings(activeArtifact, true)}
                    >
                      {t("image.modal.useSameSettings", { defaultValue: "Use same settings" })}
                    </button>
                    <button
                      className="secondary-button"
                      type="button"
                      onClick={() => void onVarySeed(activeArtifact)}
                      disabled={imageBusy}
                    >
                      {t("image.modal.varySeed", { defaultValue: "Vary seed" })}
                    </button>
                  </div>
                )}
                <div className="button-row">
                  <button
                    className="secondary-button"
                    type="button"
                    disabled={!activeArtifact.imagePath}
                    onClick={() => void onOpenExternalUrl(activeArtifact.imagePath as string)}
                  >
                    {t("image.modal.open", { defaultValue: "Open" })}
                  </button>
                  <button
                    className="secondary-button"
                    type="button"
                    disabled={!activeArtifact.imagePath}
                    onClick={() => void onRevealPath(activeArtifact.imagePath as string)}
                  >
                    {t("image.modal.reveal", { defaultValue: "Reveal" })}
                  </button>
                  <button
                    className="secondary-button danger-button"
                    type="button"
                    onClick={() => void onDeleteArtifact(activeArtifact.artifactId)}
                  >
                    {t("image.modal.delete", { defaultValue: "Delete" })}
                  </button>
                </div>
              </div>
            </div>
          ) : null)}
        </div>
        <div className="modal-footer">{buttons}</div>
      </div>
    </div>
  );
}
