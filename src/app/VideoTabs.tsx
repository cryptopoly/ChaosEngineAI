import { VideoModelsPage } from "../features/video/VideoModelsPage";
import { VideoStudioTab } from "../features/video/VideoStudioTab";
import { VideoGalleryTab } from "../features/video/VideoGalleryTab";
import { VideoUpscaleTab } from "../features/videoupscale/VideoUpscaleTab";
import { confirmRestart } from "../features/server/restartConfirm";
import { useRefreshWhileOpen } from "../hooks/useRefreshWhileOpen";
import type { AppTabContext } from "./context";

export function VideoModelsView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    videoState,
    modelsAvailability,
    setAreaAvailability,
    fileRevealLabel,
    nativeBackends,
    setActiveTab,
    handleOpenExternalUrl,
    handleRevealPath,
  } = ctx;
  return (
    <VideoModelsPage
      catalog={videoState.videoCatalog}
      catalogLoading={!videoState.videoCatalogSettled}
      latest={videoState.latestVideoDiscoverResults}
      searchInput={videoState.videoDiscoverSearchInput}
      onSearchInputChange={videoState.setVideoDiscoverSearchInput}
      taskFilter={videoState.videoDiscoverTaskFilter}
      onTaskFilterChange={videoState.setVideoDiscoverTaskFilter}
      sort={videoState.videoDiscoverSort}
      onSortChange={videoState.setVideoDiscoverSort}
      availability={modelsAvailability.video}
      onAvailabilityChange={(value) => setAreaAvailability("video", value)}
      activeVideoDownloads={videoState.activeVideoDownloads}
      selectedVideoVariant={videoState.selectedVideoVariant}
      // The runtime reports a repo; several rows can share one. The row
      // selected in the Studio is the one that was loaded when its repo
      // matches, otherwise the first row with that repo (as before).
      loadedVideoVariantId={
        videoState.selectedVideoLoaded
          ? videoState.selectedVideoVariant?.id ?? null
          : videoState.loadedVideoVariant?.id ?? null
      }
      fileRevealLabel={fileRevealLabel}
      nativeBackends={nativeBackends}
      hostSystem={workspace.system}
      onActiveTabChange={setActiveTab}
      onOpenVideoStudio={videoState.openVideoStudio}
      onVideoDownload={(repo, modelId) => void videoState.handleVideoDownload(repo, modelId)}
      onCancelVideoDownload={(repo) => void videoState.handleCancelVideoDownload(repo)}
      onDeleteVideoDownload={(repo) => void videoState.handleDeleteVideoDownload(repo)}
      onOpenExternalUrl={(url) => void handleOpenExternalUrl(url)}
      onRevealPath={(path) => void handleRevealPath(path)}
      onTerritoryGateChanged={() => void videoState.refreshVideoData()}
    />
  );
}

export function VideoStudioView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    imgState,
    videoState,
    tauriBackend,
    nativeBackends,
    busy,
    busyAction,
    backendOnline,
    setActiveTab,
    settings,
    installingCudaTorch,
    cudaTorchRawResult,
    handleInstallCudaTorch,
    handleOpenExternalUrl,
    handleRevealPath,
  } = ctx;
  const {
    handleRestartServer,
  } = settings;
  return (
    <VideoStudioTab
      videoCatalog={videoState.videoCatalogWithLatest}
      catalogLoading={!videoState.videoCatalogSettled}
      residentChatModelGb={workspace.runtime.residentModelGb}
      residentChatModelCount={workspace.runtime.residentModelCount}
      hostSystem={workspace.system}
      selectedVideoModelId={videoState.selectedVideoModelId}
      onSelectedVideoModelIdChange={videoState.setSelectedVideoModelId}
      selectedVideoVariant={videoState.selectedVideoVariant}
      selectedVideoFamily={videoState.selectedVideoFamily}
      selectedVideoLoaded={videoState.selectedVideoLoaded}
      selectedVideoWillLoadOnGenerate={videoState.selectedVideoWillLoadOnGenerate}
      videoRuntimeLoadedDifferentModel={videoState.videoRuntimeLoadedDifferentModel}
      loadedVideoVariant={videoState.loadedVideoVariant}
      videoRuntimeStatus={videoState.videoRuntimeStatus}
      tauriBackend={tauriBackend}
      nativeBackends={nativeBackends}
      busy={busy}
      busyAction={busyAction}
      videoBusy={videoState.videoBusy}
      videoBusyLabel={videoState.videoBusyLabel}
      backendOnline={backendOnline}
      activeVideoDownloads={videoState.activeVideoDownloads}
      videoPrompt={videoState.videoPrompt}
      onVideoPromptChange={videoState.setVideoPrompt}
      videoNegativePrompt={videoState.videoNegativePrompt}
      videoStartImage={videoState.videoStartImage}
      onVideoStartImageChange={videoState.setVideoStartImage}
      videoEndImage={videoState.videoEndImage}
      onVideoEndImageChange={videoState.setVideoEndImage}
      videoLipSync={videoState.videoLipSync}
      onVideoLipSyncChange={videoState.setVideoLipSync}
      imageGallery={imgState.imageOutputs}
      onVideoNegativePromptChange={videoState.setVideoNegativePrompt}
      videoUseRandomSeed={videoState.videoUseRandomSeed}
      onVideoUseRandomSeedChange={videoState.setVideoUseRandomSeed}
      videoSeedInput={videoState.videoSeedInput}
      onVideoSeedInputChange={videoState.setVideoSeedInput}
      videoWidth={videoState.videoWidth}
      onVideoWidthChange={videoState.setVideoWidth}
      videoHeight={videoState.videoHeight}
      onVideoHeightChange={videoState.setVideoHeight}
      videoNumFrames={videoState.videoNumFrames}
      onVideoNumFramesChange={videoState.setVideoNumFrames}
      videoFps={videoState.videoFps}
      onVideoFpsChange={videoState.setVideoFps}
      videoSteps={videoState.videoSteps}
      onVideoStepsChange={videoState.setVideoSteps}
      videoGuidance={videoState.videoGuidance}
      onVideoGuidanceChange={videoState.setVideoGuidance}
      videoUseNf4={videoState.videoUseNf4}
      onVideoUseNf4Change={videoState.setVideoUseNf4}
      videoEnableLtxRefiner={videoState.videoEnableLtxRefiner}
      onVideoEnableLtxRefinerChange={videoState.setVideoEnableLtxRefiner}
      videoCfgDecay={videoState.videoCfgDecay}
      onVideoCfgDecayChange={videoState.setVideoCfgDecay}
      videoPreviewVae={videoState.videoPreviewVae}
      onVideoPreviewVaeChange={videoState.setVideoPreviewVae}
      videoFp8LayerwiseCasting={videoState.videoFp8LayerwiseCasting}
      onVideoFp8LayerwiseCastingChange={videoState.setVideoFp8LayerwiseCasting}
      videoCacheStrategy={videoState.videoCacheStrategy}
      onVideoCacheStrategyChange={videoState.setVideoCacheStrategy}
      videoCacheRelL1Thresh={videoState.videoCacheRelL1Thresh}
      onVideoCacheRelL1ThreshChange={videoState.setVideoCacheRelL1Thresh}
      videoStgScale={videoState.videoStgScale}
      onVideoStgScaleChange={videoState.setVideoStgScale}
      videoFastPreview={videoState.videoFastPreview}
      onVideoFastPreviewChange={videoState.setVideoFastPreview}
      onActiveTabChange={setActiveTab}
      onPreloadVideoModel={(variant) => void videoState.handlePreloadVideoModel(variant)}
      onUnloadVideoModel={(variant) => void videoState.handleUnloadVideoModel(variant)}
      onVideoDownload={(repo, modelId) => void videoState.handleVideoDownload(repo, modelId)}
      ltx2Install={videoState.ltx2Install}
      onGenerateVideo={(options) => void videoState.handleVideoGenerate(options)}
      onOpenExternalUrl={(url) => void handleOpenExternalUrl(url)}
      onRestartServer={() => void confirmRestart().then((yes) => { if (yes) void handleRestartServer(); })}
      onInstallVideoOutputDeps={(packages) => videoState.handleInstallVideoOutputDeps(packages)}
      onInstallVideoGpuRuntime={() => videoState.handleInstallVideoGpuRuntime()}
      onInstallCudaTorch={() => void handleInstallCudaTorch()}
      installingCudaTorch={installingCudaTorch}
      cudaTorchResult={cudaTorchRawResult}
      mlxVideoStatus={videoState.mlxVideoStatus}
      installingMlxVideo={videoState.installingMlxVideo}
      onRefreshMlxVideoStatus={() => void videoState.refreshMlxVideoStatus()}
      onInstallMlxVideo={() => videoState.handleInstallMlxVideo()}
      gpuBundleJob={videoState.gpuBundleJob}
      videoOutputs={videoState.videoOutputs}
      onRevealPath={(path) => void handleRevealPath(path)}
    />
  );
}

export function VideoGalleryView({ ctx }: { ctx: AppTabContext }) {
  const {
    videoState,
    setActiveTab,
    handleRevealPath,
    backendOnline,
  } = ctx;
  useRefreshWhileOpen(backendOnline, videoState.refreshVideoOutputs);
  return (
    <VideoGalleryTab
      videoOutputs={videoState.videoOutputs}
      videoOutputsLoad={videoState.videoOutputsLoad}
      onReloadVideoOutputs={() => void videoState.refreshVideoOutputs()}
      videoCatalog={videoState.videoCatalog}
      imageOutputs={ctx.imgState.imageOutputs}
      videoBusy={videoState.videoBusy}
      onActiveTabChange={setActiveTab}
      onOpenVideoStudio={(modelId) => videoState.openVideoStudio(modelId)}
      onRevealPath={(path) => void handleRevealPath(path)}
      onDeleteVideoArtifact={(id) => void videoState.handleDeleteVideoOutput(id)}
    />
  );
}

export function VideoUpscaleView({ ctx }: { ctx: AppTabContext }) {
  const { handleRevealPath, handleOpenFilePath, setActiveTab } = ctx;
  return (
    <VideoUpscaleTab
      onRevealPath={(path) => void handleRevealPath(path)}
      onOpenPath={(path) => void handleOpenFilePath(path)}
      onOpenGallery={() => setActiveTab("video-gallery")}
    />
  );
}
