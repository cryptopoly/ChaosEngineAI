/**
 * Image Studio (D0173 to D0175): the form on the left (model with one status line, prompt, shape, size,
 * quality, then "More options" and "Expert" closed with a summary), the cost strip with Generate pinned under
 * it, and the result on the right. This file wires the state; the derived values live in `useImageStudioModel`
 * and `useImageStudioGroups`, the parts in the ImageStudio* siblings.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useBusyAdvice } from "../../hooks/useBusyAdvice";
import { MediaStudioBoosters } from "../../components/MediaStudioBoosters";
import { ActionMenu, type ActionMenuItem } from "../../components/ActionMenu";
import { Disclosure } from "../../components/Disclosure";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { StudioShell } from "../../components/StudioShell";
import { cautionCoveredByFit, readVariantFit } from "../../components/models/fit";
import { variantSeconds } from "../../utils/timeEstimate";
import { imageMenuItems } from "./imageMenu";
import { NO_ACK, ackKey, isAcked, type DangerAck } from "../../components/studioGating";
import { ImageStudioRuntimeBanner } from "./ImageStudioRuntimeBanner";
import { ImageStudioSafetyCallout } from "./ImageStudioSafetyCallout";
import { ImageStudioShape } from "./ImageStudioShape";
import { ImageStudioMoreOptions } from "./ImageStudioMoreOptions";
import { ImageStudioExpert } from "./ImageStudioExpert";
import { ImageStudioRecommended } from "./ImageStudioRecommended";
import { ImageStudioResults } from "./ImageStudioResults";
import { ImageStudioModelHeader } from "./ImageStudioModelHeader";
import { ImageStudioInputs } from "./ImageStudioInputs";
import { ImageStudioGenerateStrip } from "./ImageStudioGenerateStrip";
import { ImageStudioLargerSizes } from "./ImageStudioLargerSizes";
import { offerSizes, splitSizeOffers } from "./imageStudioSizes";
import { imageStudioLabels } from "./imageStudioLabels";
import { useImageStudioModel } from "./useImageStudioModel";
import { useImageStudioGroups } from "./useImageStudioGroups";
import "./imageStudio.css";
import { assessImageGenerationSafety, previewSize } from "../../utils/images";
import { IMAGE_ASPECTS, nearestAspect, nearestMegapixels } from "../../utils/sizePresets";
import { modelsPageRequest } from "../../constants/tabRedirects";
import { imageRunSteps } from "../image/studioPresets";

import type { ImageStudioTabProps } from "./imageStudioProps";

export type { ImageStudioTabProps };

export function ImageStudioTab(props: ImageStudioTabProps) {
  const {
    imageCatalog,
    modelsChecking = false,
    selectedImageModelId,
    onSelectedImageModelIdChange,
    selectedImageVariant,
    selectedImageFamily,
    selectedImageLoaded,
    selectedImageWillLoadOnGenerate,
    imageRuntimeLoadedDifferentModel,
    loadedImageVariant,
    imageRuntimeStatus,
    busy,
    busyAction,
    imageBusy,
    imageBusyLabel,
    backendOnline,
    nativeBackends,
    imageNegativePrompt,
    imageReferences,
    imageReferenceStrength,
    onImageReferenceStrengthChange,
    onImageNegativePromptChange,
    imageWidth,
    onImageWidthChange,
    imageHeight,
    onImageHeightChange,
    imageSteps,
    onImageStepsChange,
    imageGuidance,
    onImageGuidanceChange,
    imageBatchSize,
    onImageBatchSizeChange,
    imageUseRandomSeed,
    onImageUseRandomSeedChange,
    imageSeedInput,
    onImageSeedInputChange,
    imageOutputs,
    recentImageOutputs,
    onActiveTabChange,
    onOpenImageGallery,
    onSubmitImageGeneration,
    onApplyImageQuality,
    imageDraftMode,
    onImageDraftModeChange,
    imageSampler,
    onImageSamplerChange,
    imageCacheStrategy,
    onImageCacheStrategyChange,
    imageCacheRelL1Thresh,
    onImageCacheRelL1ThreshChange,
    imageCfgDecay,
    onImageCfgDecayChange,
    imagePreviewVae,
    onImagePreviewVaeChange,
    imageFp8LayerwiseCasting,
    onImageFp8LayerwiseCastingChange,
    hostSystem,
    onPreloadImageModel,
    onUnloadImageModel,
    onInstallImageRuntime,
    onInstallCudaTorch,
    installingCudaTorch,
    cudaTorchResult,
    gpuBundleJob,
    onOpenExternalUrl,
    onRestartServer,
    onUseSameImageSettings,
    onVaryImageSeed,
    onRevealPath,
    onDeleteImageArtifact,
    onUpscaleImage,
  } = props;
  const { t } = useTranslation("studio");
  const [installingImageRuntime, setInstallingImageRuntime] = useState(false);
  // Per-configuration acknowledgement that unlocks Generate when the image
  // safety heuristic flags a danger-level run. Image OOMs on MPS are less
  // catastrophic than video (the sidecar may just die rather than kernel-
  // panic the Mac), but FLUX dev at 2K on a 32 GB Mac is still a reliable
  // way to nuke the backend — worth a conscious "I know what I'm doing"
  // step. Resets whenever variant / width / height change.
  const [dangerAck, setDangerAck] = useState<DangerAck>(NO_ACK);
  // Preview runs smaller than the size on screen, and its time is the smaller run's (M20).
  const runSize = imageDraftMode
    ? previewSize(imageWidth, imageHeight, selectedImageVariant?.minSide)
    : { width: imageWidth, height: imageHeight };
  const dangerKey = ackKey([selectedImageVariant?.id, imageWidth, imageHeight]);
  const dangerOverrideAck = isAcked(dangerAck, dangerKey);

  async function handleInstallImageRuntime() {
    if (installingImageRuntime) return;
    setInstallingImageRuntime(true);
    try {
      const result = await onInstallImageRuntime();
      if (result.ok && result.output.toLowerCase().includes("restart")) {
        onRestartServer();
      }
    } finally {
      setInstallingImageRuntime(false);
    }
  }

  const model = useImageStudioModel(props);
  const {
    installedCatalog, hasInstalledImageModels, variantEngine, bannerRuntimeStatus, stepPresets, fixedSteps,
    selectedImageDownload, selectedImageDownloadComplete, safetyInput, imageSafety, availableImageCacheStrategies,
    externalImageEngine, showSampler, showDiffusionCache, acceptsGuidance, showCfgDecay, showPreviewVae, showFp8,
    imageMaxSide, imageMinSide, imageSizeLimit,
  } = model;
  const runSteps = imageRunSteps(selectedImageVariant, imageSteps, imageSampler);
  const labels = imageStudioLabels(t, availableImageCacheStrategies);
  const { qualityLabelFor, qualityHintFor, samplerLabelFor, samplerHintFor, cacheStrategyLabelFor, cacheStrategyHintFor } = labels;

  // Why a size button is off: a size under the model's smallest side used to say "Above this model's size limit".
  const sizeOffReason = (size: { width: number; height: number }) =>
    Math.min(size.width, size.height) < imageMinSide
      ? t("sizePresets.underLimit", { min: imageMinSide, defaultValue: "Below this model's smallest size ({min} px)." })
      : t("sizePresets.overLimit");
  const activeImageAspect = nearestAspect(imageWidth, imageHeight, IMAGE_ASPECTS);
  const activeImageMegapixels = nearestMegapixels(imageWidth, imageHeight);
  const setSize = (width: number, height: number) => {
    onImageWidthChange(width);
    onImageHeightChange(height);
  };

  const groups = useImageStudioGroups(props, { t, model, labels, activeImageAspect, activeImageMegapixels, setSize });

  function handleApplySafeImageSettings() {
    const suggestion = imageSafety.suggestion;
    if (!suggestion) return;
    onImageWidthChange(suggestion.width);
    onImageHeightChange(suggestion.height);
  }

  // One verdict per row (FU-472): a caution the Models page's fit verdict already covers is not repeated here.
  const imageRiskShown =
    imageSafety.riskLevel === "caution"
    && cautionCoveredByFit(
      readVariantFit(selectedImageVariant),
      { width: imageWidth, height: imageHeight },
      { recommendedResolution: selectedImageVariant?.recommendedResolution },
    )
      ? "safe"
      : imageSafety.riskLevel;

  // The less-used model actions live in one menu (the header keeps Models and Gallery).
  const imageMenuDisabled = imageBusy || busy || !backendOnline;
  const headerMenuItems: ActionMenuItem[] = imageMenuItems(
    t as unknown as (key: string, options: Record<string, unknown>) => string,
    {
      selected: selectedImageVariant,
      loadedVariant: loadedImageVariant,
      selectedLoaded: selectedImageLoaded,
      realGenerationAvailable: bannerRuntimeStatus.realGenerationAvailable,
      menuDisabled: imageMenuDisabled,
    },
    { openLink: onOpenExternalUrl, preload: onPreloadImageModel, unload: onUnloadImageModel },
  );

  const busyAdvice = useBusyAdvice(selectedImageVariant && imageSafety.modelFootprintGb > 0 ? imageSafety.estimatedPeakGb : null);

  // First-row sizes (D0174): a megapixel step is offered when the model allows it and the memory check does
  // not put it at danger level. The others move under More options, where the same check answers a pick.
  const sizeOffers = offerSizes(
    activeImageAspect ?? IMAGE_ASPECTS[0],
    imageSizeLimit,
    (size) => Boolean(selectedImageVariant) && assessImageGenerationSafety({ ...safetyInput, ...size }).riskLevel === "danger",
  );
  const sizeSplit = splitSizeOffers(sizeOffers, { width: imageWidth, height: imageHeight });

  // Nothing installed and nothing on its way: the one card is the form, as in Video Studio (IMG-17). Sizes, options and
  // an engine to install for a model nobody chose do not stand beside it.
  const formShown = hasInstalledImageModels || modelsChecking || imageCatalog.length === 0 || Boolean(selectedImageDownload);

  // One status line under the model (D0173). The engine banner sits behind its Details, unless it has
  // something to act on (no runtime, a CPU-only torch, a restart to finish an install): then it stays in view.
  const runtimeNeedsAttention =
    (!bannerRuntimeStatus.realGenerationAvailable && !externalImageEngine)
    || Boolean(bannerRuntimeStatus.torchInstallWarning)
    || Boolean(cudaTorchResult?.ok && cudaTorchResult.requiresRestart);
  const runtimeBanner = (
    <ImageStudioRuntimeBanner
      hostSystem={hostSystem}
      imageRuntimeStatus={bannerRuntimeStatus}
      selectedImageVariant={selectedImageVariant}
      selectedImageLoaded={selectedImageLoaded}
      selectedImageWillLoadOnGenerate={selectedImageWillLoadOnGenerate}
      imageRuntimeLoadedDifferentModel={imageRuntimeLoadedDifferentModel}
      loadedImageVariant={loadedImageVariant}
      busy={busy}
      busyAction={busyAction}
      imageBusy={imageBusy}
      backendOnline={backendOnline}
      onRestartServer={onRestartServer}
      onInstallCudaTorch={onInstallCudaTorch}
      installingCudaTorch={installingCudaTorch}
      cudaTorchResult={cudaTorchResult}
      installingImageRuntime={installingImageRuntime}
      gpuBundleJob={gpuBundleJob}
      onInstallImageRuntime={() => void handleInstallImageRuntime()}
      nativeBackends={nativeBackends}
      hideBoosters
    />
  );

  return (
    <>
      <PageHeaderActions>
        <button className="secondary-button" type="button" onClick={() => onActiveTabChange(modelsPageRequest("image"))}>
          {t("studioKit.models", { defaultValue: "Models" })}
        </button>
        <button className="secondary-button" type="button" onClick={() => onOpenImageGallery()}>
          {t("imageStudio.actions.gallery", { defaultValue: "Gallery" })}
        </button>
        {headerMenuItems.length > 0 ? (
          <ActionMenu label={t("studioKit.moreActions", { defaultValue: "More actions" })} items={headerMenuItems} />
        ) : null}
      </PageHeaderActions>
      <StudioShell
        studioId="image"
        layout="split"
        header={
          <ImageStudioModelHeader
            installedCatalog={installedCatalog}
            hasInstalledImageModels={hasInstalledImageModels}
            selectedImageModelId={selectedImageModelId}
            onSelectedImageModelIdChange={onSelectedImageModelIdChange}
            selectedImageVariant={selectedImageVariant}
            selectedImageFamily={selectedImageFamily}
            selectedImageLoaded={selectedImageLoaded}
            selectedImageWillLoadOnGenerate={selectedImageWillLoadOnGenerate}
            selectedImageDownloadComplete={selectedImageDownloadComplete}
            imageBusy={imageBusy}
            imageOutputs={imageOutputs}
            runtimeBanner={runtimeBanner}
            runtimeNeedsAttention={runtimeNeedsAttention}
            imageCatalog={imageCatalog}
            checking={modelsChecking}
            onReloadModels={props.onReloadModels}
            hasPictures={imageReferences.length > 0}
            onGetModel={() => onActiveTabChange(modelsPageRequest("image", "available"))}
            mfluxInstall={props.mfluxInstall}
          />
        }
        inputs={<ImageStudioInputs {...props} formShown={formShown} selectedImageDownload={selectedImageDownload} />}
        presets={
          !formShown ? undefined : (
          <div className="control-stack image-studio__presets">
            <ImageStudioShape
              imageWidth={imageWidth}
              imageHeight={imageHeight}
              onSizeChange={setSize}
              sizeLimit={imageSizeLimit}
              sizeOffers={sizeOffers}
              sizeOffReason={sizeOffReason}
              stepPresets={stepPresets}
              runSteps={runSteps}
              onApplyImageQuality={onApplyImageQuality}
              qualityLabelFor={qualityLabelFor}
              qualityHintFor={qualityHintFor}
              imageDraftMode={imageDraftMode}
              onImageDraftModeChange={onImageDraftModeChange}
            />

            {selectedImageVariant?.maxPixels
              && Number.isFinite(imageWidth) && Number.isFinite(imageHeight)
              && imageWidth * imageHeight > selectedImageVariant.maxPixels ? (
              <p className="muted-text" role="note">
                {t("imageStudio.fields.maxPixelsNote", {
                  defaultValue:
                    "{name} renders at most {megapixels} megapixels; this size is reduced to fit, keeping its shape.",
                  name: selectedImageVariant.name,
                  megapixels: (selectedImageVariant.maxPixels / 1_000_000).toFixed(1),
                })}
              </p>
            ) : null}

            {/* Shown for caution and danger; only danger holds Generate, until the box in the run estimate is ticked. */}
            {imageRiskShown !== "safe" && selectedImageVariant ? (
              <ImageStudioSafetyCallout
                imageSafety={imageSafety}
                imageBusy={imageBusy}
                onApplySafe={handleApplySafeImageSettings}
                onBrowseSmaller={() => onActiveTabChange(modelsPageRequest("image", "available"))}
              />
            ) : null}
          </div>
          )
        }
        options={
          !formShown ? undefined : (
          <Disclosure
            id="options"
            title={t("imageStudio.moreOptions", { defaultValue: "More options" })}
            summary={groups.optionsSummary}
            changed={groups.optionsChanged}
            onReset={groups.resetOptions}
          >
            <div className="control-stack">
              <ImageStudioMoreOptions
                selectedImageVariant={selectedImageVariant}
                imageBusy={imageBusy}
                imageNegativePrompt={imageNegativePrompt}
                onImageNegativePromptChange={onImageNegativePromptChange}
                imageReferences={imageReferences}
                imageReferenceStrength={imageReferenceStrength}
                onImageReferenceStrengthChange={onImageReferenceStrengthChange}
                imageMinSide={imageMinSide}
                imageMaxSide={imageMaxSide}
                imageWidth={imageWidth}
                onImageWidthChange={onImageWidthChange}
                imageHeight={imageHeight}
                onImageHeightChange={onImageHeightChange}
                imageBatchSize={imageBatchSize}
                onImageBatchSizeChange={onImageBatchSizeChange}
                imageUseRandomSeed={imageUseRandomSeed}
                onImageUseRandomSeedChange={onImageUseRandomSeedChange}
                imageSeedInput={imageSeedInput}
                onImageSeedInputChange={onImageSeedInputChange}
                largerSizes={
                  sizeSplit.larger.length > 0 ? (
                    <ImageStudioLargerSizes sizes={sizeSplit.larger} activeId={sizeSplit.activeId} onSizeChange={setSize} />
                  ) : null
                }
              />
            </div>
          </Disclosure>
          )
        }
        expert={
          !formShown ? undefined : (
          <Disclosure
            id="expert"
            title={t("disclosure.expert", { defaultValue: "Expert" })}
            summary={groups.expertSummary}
            changed={groups.expertChanged}
            onReset={groups.resetExpert}
          >
            <div className="control-stack">
              <ImageStudioExpert
                recommended={
                  selectedImageVariant?.availableLocally ? (
                    <ImageStudioRecommended
                      recommendation={selectedImageVariant.recommendedSettings}
                      rows={groups.estimateRows}
                      appliers={groups.recommendationAppliers}
                      labelFor={(kind, id) =>
                        kind === "sampler" ? samplerLabelFor(id) : kind === "cacheStrategy" ? cacheStrategyLabelFor(id) : qualityLabelFor(id)
                      }
                      disabled={imageBusy}
                    />
                  ) : null
                }
                boosters={
                  imageRuntimeStatus.realGenerationAvailable ? (
                    <MediaStudioBoosters selectedVariant={selectedImageVariant} nativeBackends={nativeBackends} hostSystem={hostSystem} />
                  ) : null
                }
                fixedSteps={fixedSteps}
                imageSteps={imageSteps}
                runSteps={runSteps}
                onImageStepsChange={onImageStepsChange}
                acceptsGuidance={acceptsGuidance}
                imageGuidance={imageGuidance}
                onImageGuidanceChange={onImageGuidanceChange}
                showSampler={showSampler}
                imageSampler={imageSampler}
                onImageSamplerChange={onImageSamplerChange}
                samplerLabelFor={samplerLabelFor}
                samplerHintFor={samplerHintFor}
                showDiffusionCache={showDiffusionCache}
                availableImageCacheStrategies={availableImageCacheStrategies}
                imageCacheStrategy={imageCacheStrategy}
                onImageCacheStrategyChange={onImageCacheStrategyChange}
                cacheStrategyLabelFor={cacheStrategyLabelFor}
                cacheStrategyHintFor={cacheStrategyHintFor}
                imageCacheRelL1Thresh={imageCacheRelL1Thresh}
                onImageCacheRelL1ThreshChange={onImageCacheRelL1ThreshChange}
                showCfgDecay={showCfgDecay}
                imageCfgDecay={imageCfgDecay}
                onImageCfgDecayChange={onImageCfgDecayChange}
                showPreviewVae={showPreviewVae}
                imagePreviewVae={imagePreviewVae}
                onImagePreviewVaeChange={onImagePreviewVaeChange}
                showFp8={showFp8}
                imageFp8LayerwiseCasting={imageFp8LayerwiseCasting}
                onImageFp8LayerwiseCastingChange={onImageFp8LayerwiseCastingChange}
              />
            </div>
          </Disclosure>
          )
        }
        estimate={
          !formShown ? undefined : (
          <ImageStudioGenerateStrip
            selectedImageVariant={selectedImageVariant}
            selectedImageDownloadComplete={selectedImageDownloadComplete}
            variantEngine={variantEngine}
            imageRuntimeStatus={imageRuntimeStatus}
            imageBusy={imageBusy}
            imageBusyLabel={imageBusyLabel}
            imageSafety={imageSafety}
            imageRiskShown={imageRiskShown}
            dangerOverrideAck={dangerOverrideAck}
            onAckChange={(checked) => setDangerAck({ key: dangerKey, checked })}
            seconds={variantSeconds(selectedImageVariant, "image", { ...runSize, steps: runSteps })}
            basis={groups.estimateBasis}
            busyAdvice={busyAdvice}
            onSubmit={() => onSubmitImageGeneration({ runAnyway: dangerOverrideAck })}
          />
          )
        }
        results={
          <ImageStudioResults
            recentImageOutputs={recentImageOutputs}
            imageCatalog={imageCatalog}
            imageBusy={imageBusy}
            hasModels={formShown}
            onUseSameImageSettings={onUseSameImageSettings}
            onVaryImageSeed={onVaryImageSeed}
            onOpenExternalUrl={onOpenExternalUrl}
            onRevealPath={onRevealPath}
            onDeleteImageArtifact={onDeleteImageArtifact}
            onUpscaleImage={onUpscaleImage}
            onOpenImageGallery={() => onOpenImageGallery()}
            onOpenSettings={() => onActiveTabChange("settings")}
          />
        }
      />
    </>
  );
}
