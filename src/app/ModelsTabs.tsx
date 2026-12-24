import { useEffect } from "react";
import { updateSettings as updateSettingsApi } from "../api";
import { rescanLibrary } from "../api/models";
import { ChatModelsPage } from "../features/models/ChatModelsPage";
import { modelsPageRequest } from "../constants";
import { ConversionTab } from "../features/conversion/ConversionTab";
import type { AppTabContext } from "./context";
import { firstModelFor, hasChatModel } from "./firstModels";

export function ChatModelsView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    chatLibrary,
    models,
    modelsAvailability,
    setAreaAvailability,
    isAppleSilicon,
    enabledDirectoryCount,
    fileRevealLabel,
    refreshWorkspace,
    handleDeleteModel,
    prepareCatalogConversion,
    openModelSelector,
    handleOpenExternalUrl,
    handleRevealPath,
  } = ctx;
  const {
    searchInput,
    setSearchInput,
    hub,
    setDetailFamilyId,
    activeDownloads,
    discoverCapFilter,
    setDiscoverCapFilter,
    discoverFormatFilter,
    setDiscoverFormatFilter,
    discoverAccelFilter,
    setDiscoverAccelFilter,
    chatModelsBackendFilter,
    setChatModelsBackendFilter,
    chatModelsSort,
    setChatModelsSort,
    chatModelsSortDir,
    setChatModelsSortDir,
    handleDownloadModel,
    handleCancelModelDownload,
    handleDeleteModelDownload,
  } = models;
  return (
    <ChatModelsPage
      families={workspace.featuredModels}
      library={chatLibrary}
      activeDownloads={activeDownloads}
      scan={{
        status: workspace.libraryStatus,
        // The real folder is the one that cannot be opened. The chosen model folder has a notice of its own above.
        folders: (workspace.settings?.modelDirectories ?? [])
          .filter((folder) => folder.id !== "hf-cache" || !workspace.settings?.modelFolderMissing)
          .map((folder) => ({ ...folder, path: folder.realPath ?? folder.path })),
        onRescan: () => rescanLibrary().then(() => refreshWorkspace()),
      }}
      searchInput={searchInput}
      onSearchInputChange={setSearchInput}
      hub={hub}
      capFilter={discoverCapFilter}
      onCapFilterChange={setDiscoverCapFilter}
      formatFilter={discoverFormatFilter}
      onFormatFilterChange={setDiscoverFormatFilter}
      accelFilter={discoverAccelFilter}
      onAccelFilterChange={setDiscoverAccelFilter}
      backendFilter={chatModelsBackendFilter}
      onBackendFilterChange={setChatModelsBackendFilter}
      sort={chatModelsSort}
      sortDir={chatModelsSortDir}
      onSortChange={(sort, dir) => {
        setChatModelsSort(sort);
        setChatModelsSortDir(dir);
      }}
      availability={modelsAvailability.chat}
      onAvailabilityChange={(value) => setAreaAvailability("chat", value)}
      accelCompat={{
        dflashModels: workspace.system.dflash?.supportedModels ?? [],
        mtplxModels: workspace.system.mtplx?.supportedModels ?? [],
        tensorfoldModels: workspace.system.tensorfold?.supportedModels ?? [],
        turboInstalled: Boolean(workspace.system.llamaServerTurboPath),
        turboquantMlxAvailable: workspace.system.availableCacheStrategies?.some((s) => s.id === "turboquant" && s.available) ?? false,
        appleSilicon: isAppleSilicon,
      }}
      hostSystem={workspace.system}
      loadedModel={workspace.runtime.loadedModel}
      availableMemoryGb={workspace.system.availableMemoryGb}
      enabledDirectoryCount={enabledDirectoryCount}
      fileRevealLabel={fileRevealLabel}
      favoriteModelRefs={workspace.settings?.favoriteModelRefs ?? []}
      onToggleFavoriteModel={(ref) => {
        const current = workspace.settings?.favoriteModelRefs ?? [];
        const next = current.includes(ref)
          ? current.filter((r) => r !== ref)
          : [...current, ref];
        void updateSettingsApi({ favoriteModelRefs: next }).then(() => {
          void refreshWorkspace();
        });
      }}
      firstModelId={hasChatModel(ctx) === false ? firstModelFor(ctx)?.id : null}
      onDownloadModel={(repo, file) => void handleDownloadModel(repo, file)}
      onCancelModelDownload={(repo) => void handleCancelModelDownload(repo)}
      onDeleteModelDownload={(repo, path) => void handleDeleteModelDownload(repo, path)}
      onDeleteModel={(item) => void handleDeleteModel(item)}
      onPrepareCatalogConversion={prepareCatalogConversion}
      onOpenModelSelector={openModelSelector}
      onOpenFamilyDetails={setDetailFamilyId}
      onOpenExternalUrl={(url) => void handleOpenExternalUrl(url)}
      onRevealPath={(path) => void handleRevealPath(path)}
    />
  );
}

export function ConversionView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    chatLibrary,
    settings,
    conversionSource,
    conversionVariant,
    conversionReady,
    convertibleLibrary,
    nativeBackends,
    launchCacheLabel,
    busy,
    backendOnline,
    conversionStartedAt,
    conversionError,
    showConversionPicker,
    showConversionModal,
    fileRevealLabel,
    setShowConversionPicker,
    setShowConversionModal,
    handleConvertModel,
    showRunningConversion,
    handleCancelConversion,
    handlePickConversionOutputDir,
    prepareLibraryConversion,
    handleRevealPath,
  } = ctx;
  const {
    preview,
    conversionDraft,
    lastConversion,
    setConversionDraft,
    updateConversionDraft,
  } = settings;
  // A conversion goes on when the window is reloaded: its dialog comes back with the page (MS-15).
  useEffect(() => {
    if (backendOnline) void showRunningConversion();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline]);
  return (
    <ConversionTab
      conversionSource={conversionSource}
      conversionVariant={conversionVariant}
      conversionDraft={conversionDraft}
      lastConversion={lastConversion}
      conversionReady={conversionReady}
      convertibleLibrary={convertibleLibrary}
      nativeBackends={nativeBackends}
      preview={preview}
      workspace={{ system: workspace.system, library: chatLibrary }}
      launchCacheLabel={launchCacheLabel}
      busy={busy}
      conversionStartedAt={conversionStartedAt}
      conversionError={conversionError}
      showConversionPicker={showConversionPicker}
      showConversionModal={showConversionModal}
      fileRevealLabel={fileRevealLabel}
      onConversionDraftChange={updateConversionDraft}
      onConversionDraftReset={() =>
        setConversionDraft({
          modelRef: "", path: "", hfRepo: "", outputPath: "",
          quantize: true, qBits: 4, qGroupSize: 64, dtype: "float16", measureQuality: true,
        })
      }
      onConvertModel={() => void handleConvertModel()}
      onCancelConversion={() => void handleCancelConversion()}
      onPickConversionOutputDir={() => void handlePickConversionOutputDir()}
      onShowConversionPickerChange={setShowConversionPicker}
      onShowConversionModalChange={setShowConversionModal}
      onPrepareLibraryConversion={prepareLibraryConversion}
      onOpenChatModels={() => ctx.setActiveTab(modelsPageRequest("chat", "available"))}
      onRevealPath={(path) => void handleRevealPath(path)}
    />
  );
}
