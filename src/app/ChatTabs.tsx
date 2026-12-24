import { useEffect } from "react";
import { deleteSessionDocument } from "../api";
import { ChatTab } from "../features/chat/ChatTab";
import { OPEN_TAB_EVENT } from "../features/chat/studioChat";
import type { TabId } from "../types";
import { CompareView } from "../features/chat/CompareView";
import { HtmlChallengeTab } from "../features/chat/HtmlChallengeTab";
import { modelsPageRequest } from "../constants";
import type { AppTabContext } from "./context";
import { firstModelOffers } from "./firstModels";

export function ChatView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    chat,
    settings,
    busy,
    busyAction,
    loadingModelName,
    endingLoad,
    endLoad,
    activeThreadOption,
    libraryChatOptions,
    refreshWorkspace,
    setError,
    setActiveTab,
    openModelSelector,
    handleUnloadModel,
    handleLoadModel,
    handleDetailsToggle,
  } = ctx;
  const {
    setActiveChatId,
    threadTitleDraft,
    setThreadTitleDraft,
    draftMessage,
    setDraftMessage,
    chatBusySessionId,
    detachedTurn,
    pendingImages,
    setPendingImages,
    chatScrollRef,
    sortedChatSessions,
    activeChat,
    activeThinkingMode,
    handleCreateSession,
    handleRenameActiveThread,
    handleToggleThreadPin,
    handleThinkingModeChange,
    handleDeleteSession,
    sendMessage,
  } = chat;
  const {
    launchSettings,
    installingPackage,
    handleInstallPackage,
  } = settings;
  const loadedModel = workspace.runtime.loadedModel;
  // A GGUF with a projector, loaded with Vision off: the composer offers to reload it with Vision on, which also
  // turns the launch setting on so the next load keeps it.
  const reloadWithVision = loadedModel?.visionAvailable && !loadedModel.visionEnabled
    ? () => {
        settings.updateLaunchSetting("vision", true);
        void handleLoadModel({
          modelRef: loadedModel.ref,
          modelName: loadedModel.name,
          canonicalRepo: loadedModel.canonicalRepo ?? null,
          source: loadedModel.source,
          backend: loadedModel.backend,
          path: loadedModel.path ?? undefined,
          contextTokens: loadedModel.requestedContextTokens ?? loadedModel.contextTokens,
          vision: true,
          busyLabel: "Reloading with Vision on...",
        });
      }
    : undefined;
  // D-60: a studio job card's "Open in Library" asks for a tab.
  useEffect(() => {
    const onOpen = (event: Event) => {
      const tab = (event as CustomEvent<TabId>).detail;
      if (tab) setActiveTab(tab);
    };
    window.addEventListener(OPEN_TAB_EVENT, onOpen);
    return () => window.removeEventListener(OPEN_TAB_EVENT, onOpen);
  }, [setActiveTab]);
  return (
    <ChatTab
      sortedChatSessions={sortedChatSessions}
      activeChat={activeChat}
      threadTitleDraft={threadTitleDraft}
      draftMessage={draftMessage}
      pendingImages={pendingImages}
      chatBusySessionId={chatBusySessionId}
      detachedTurn={detachedTurn}
      busy={busy}
      busyAction={busyAction}
      chatScrollRef={chatScrollRef}
      serverLoading={workspace.server.loading}
      loadingModelName={workspace.server.loading?.modelName ?? loadingModelName}
      endingLoad={endingLoad}
      loadedModelRef={workspace.runtime.loadedModel?.ref}
      loadedModelCapabilities={workspace.runtime.loadedModel?.capabilities ?? null}
      loadedModelEngine={workspace.runtime.loadedModel?.engine ?? null}
      engineLabel={workspace.runtime.engineLabel}
      launchSettings={launchSettings}
      warmModels={workspace.runtime.warmModels ?? []}
      activeThreadOptionKey={activeThreadOption?.key}
      onSetActiveChatId={setActiveChatId}
      onThreadTitleDraftChange={setThreadTitleDraft}
      thinkingMode={activeThinkingMode}
      onThinkingModeChange={handleThinkingModeChange}
      onDraftMessageChange={setDraftMessage}
      onPendingImagesChange={setPendingImages}
      onCreateSession={handleCreateSession}
      onToggleThreadPin={handleToggleThreadPin}
      onDeleteSession={handleDeleteSession}
      onRenameActiveThread={handleRenameActiveThread}
      onOpenModelSelector={openModelSelector}
      onUnloadModel={() => void endLoad(() => handleUnloadModel())}
      onLoadModel={handleLoadModel}
      onChatFileDrop={chat.handleChatFileDrop}
      onReloadWithVision={reloadWithVision}
      onDeleteSessionDocument={deleteSessionDocument}
      onRefreshWorkspace={async (id?: string) => { await refreshWorkspace(id); }}
      onCopyMessage={chat.handleCopyMessage}
      onRetryMessage={chat.handleRetryMessage}
      onDeleteMessage={chat.handleDeleteMessage}
      onForkAtMessage={chat.handleForkAtMessage}
      onAddVariant={chat.handleAddVariant}
      onDelveMessage={chat.handleDelveMessage}
      onDetailsToggle={handleDetailsToggle}
      onSendMessage={sendMessage}
      onSetError={setError}
      enableTools={chat.enableTools}
      onToggleTools={chat.setEnableTools}
      onCancelGeneration={chat.cancelGeneration}
      oneTurnOverride={chat.oneTurnOverride}
      onOneTurnOverrideChange={chat.setOneTurnOverride}
      availableCacheStrategies={workspace.system.availableCacheStrategies}
      dflashInfo={workspace.system.dflash}
      loadedModelCanonicalRepo={workspace.runtime.loadedModel?.canonicalRepo ?? null}
      loadedModelName={workspace.runtime.loadedModel?.name ?? null}
      onInstallPackage={handleInstallPackage}
      installingPackage={installingPackage}
      noChatModelsInstalled={libraryChatOptions.length === 0}
      firstModels={libraryChatOptions.length === 0 && workspace.libraryStatus !== "scanning" ? firstModelOffers(ctx, { quickTry: true }) : null}
      onBrowseDiscover={() => setActiveTab(modelsPageRequest("chat", "available"))}
      onOpenModels={() => setActiveTab(modelsPageRequest("chat", "installed"))}
    />
  );
}

export function CompareChatView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    settings,
    libraryChatOptions,
    handleInstallMtplx,
    installingMtplx,
    mtplxJob,
    tensorfoldControls,
    isAppleSilicon,
  } = ctx;
  const {
    launchSettings,
    handleInstallPackage,
    installingPackage,
    installLogs,
  } = settings;
  return (
    <CompareView
      modelOptions={libraryChatOptions}
      launchSettings={launchSettings}
      availableMemoryGb={workspace.system.availableMemoryGb}
      totalMemoryGb={workspace.system.totalMemoryGb}
      gpuVramTotalGb={workspace.system.gpuVramTotalGb}
      availableCacheStrategies={workspace.system.availableCacheStrategies}
      dflashInfo={workspace.system.dflash}
      turboInstalled={Boolean(workspace.system.llamaServerTurboPath)}
      mtplxSystemInfo={workspace.system.mtplx}
      onInstallMtplx={() => void handleInstallMtplx()}
      installingMtplx={installingMtplx}
      mtplxJob={mtplxJob}
      tensorfold={tensorfoldControls}
      isAppleSilicon={isAppleSilicon}
      onInstallPackage={handleInstallPackage}
      installingPackage={installingPackage}
      installLogs={installLogs}
    />
  );
}

export function HtmlChallengeView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace,
    settings,
    libraryChatOptions,
    handleInstallMtplx,
    installingMtplx,
    mtplxJob,
    tensorfoldControls,
    isAppleSilicon,
    fileRevealLabel,
    handleRevealPath,
    handleOpenFilePath,
  } = ctx;
  const {
    launchSettings,
    handleInstallPackage,
    installingPackage,
    installLogs,
  } = settings;
  return (
    <HtmlChallengeTab
      modelOptions={libraryChatOptions}
      launchSettings={launchSettings}
      availableMemoryGb={workspace.system.availableMemoryGb}
      totalMemoryGb={workspace.system.totalMemoryGb}
      gpuVramTotalGb={workspace.system.gpuVramTotalGb}
      availableCacheStrategies={workspace.system.availableCacheStrategies}
      dflashInfo={workspace.system.dflash}
      turboInstalled={Boolean(workspace.system.llamaServerTurboPath)}
      mtplxSystemInfo={workspace.system.mtplx}
      onInstallMtplx={() => void handleInstallMtplx()}
      installingMtplx={installingMtplx}
      mtplxJob={mtplxJob}
      tensorfold={tensorfoldControls}
      isAppleSilicon={isAppleSilicon}
      onInstallPackage={handleInstallPackage}
      installingPackage={installingPackage}
      installLogs={installLogs}
      fileRevealLabel={fileRevealLabel}
      onRevealPath={(path) => void handleRevealPath(path)}
      onOpenFilePath={(path) => void handleOpenFilePath(path)}
    />
  );
}
