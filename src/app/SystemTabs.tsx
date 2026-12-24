import { serverOriginFromBase } from "../utils";
import { ServerTab } from "../features/server/ServerTab";
import { SettingsTab } from "../features/settings/SettingsTab";
import { FineTuningTab } from "../features/finetuning/FineTuningTab";
import type { AppTabContext } from "./context";

export function ServerView({ ctx }: { ctx: AppTabContext }) {
  const {
    workspace, busy, busyAction, backendOnline, apiToken, selectedServerOption,
    showRemoteTest, setShowRemoteTest, testModelId, setTestModelId,
    openModelSelector, handleLoadModel, handleUnloadWarmModel,
  } = ctx;
  const { settingsDraft, setSettingsDraft, handleRestartServer, handleStopServer, handleSaveSettings } = ctx.settings;
  const remoteAccessRequested = settingsDraft.allowRemoteConnections;
  const remoteAccessActive = workspace.server.remoteAccessActive ?? false;
  const serverLanUrls = workspace.server.lanUrls ?? [];
  const localServerUrl = workspace.server.localhostUrl ?? workspace.server.baseUrl;
  const localServerOrigin = serverOriginFromBase(localServerUrl);
  const primaryLanUrl = serverLanUrls[0] ?? null;
  const primaryLanOrigin = primaryLanUrl ? serverOriginFromBase(primaryLanUrl) : null;
  const preferredPortUnavailable = workspace.server.port !== (workspace.settings?.preferredServerPort ?? 8876);
  const authHeaderFlag = apiToken
    ? ` -H 'Authorization: Bearer ${apiToken}'`
    : " -H 'Authorization: Bearer <chaosengine-api-token>'";
  const localHealthCurl = `curl -sS ${localServerOrigin}/api/health`;
  const localModelsCurl = `curl -sS ${localServerUrl}/models${authHeaderFlag}`;
  const remoteHealthCurl = primaryLanOrigin ? `curl -sS ${primaryLanOrigin}/api/health` : null;
  const remoteModelsCurl = primaryLanUrl ? `curl -sS ${primaryLanUrl}/models${authHeaderFlag}` : null;
  return (
    <ServerTab
      serverStatus={workspace.server.status}
      serverPort={workspace.server.port}
      localServerUrl={localServerUrl}
      primaryLanUrl={primaryLanUrl}
      primaryLanOrigin={primaryLanOrigin}
      remoteAccessActive={remoteAccessActive}
      remoteAccessRequested={remoteAccessRequested}
      preferredPortUnavailable={preferredPortUnavailable}
      apiKeyRequired={workspace.settings?.requireApiAuth ?? true}
      busyAction={busyAction}
      busy={busy}
      backendOnline={backendOnline}
      warmModels={workspace.runtime.warmModels ?? []}
      serverLoading={workspace.server.loading}
      requestsServed={workspace.server.requestsServed}
      activeConnections={workspace.server.activeConnections}
      engineLabel={workspace.runtime.engineLabel}
      activeGenerations={workspace.system.activeGenerations}
      settingsDraft={settingsDraft}
      logEntries={workspace.logs}
      showRemoteTest={showRemoteTest}
      testModelId={testModelId}
      apiToken={apiToken}
      localHealthCurl={localHealthCurl}
      localModelsCurl={localModelsCurl}
      remoteHealthCurl={remoteHealthCurl}
      remoteModelsCurl={remoteModelsCurl}
      recentOrphanedWorkers={workspace.server.recentOrphanedWorkers ?? []}
      selectedServerOptionKey={selectedServerOption?.key}
      onOpenModelSelector={openModelSelector}
      onRestartServer={handleRestartServer}
      onStopServer={handleStopServer}
      onLoadModel={handleLoadModel}
      onUnloadWarmModel={handleUnloadWarmModel}
      onSaveSettings={handleSaveSettings}
      onSettingsDraftChange={setSettingsDraft}
      onShowRemoteTestChange={setShowRemoteTest}
      onTestModelIdChange={setTestModelId}
    />
  );
}

export function SettingsView({ ctx }: { ctx: AppTabContext }) {
  const { workspace, apiToken, backendOnline, busyAction, sidebarPrefs, uiScalePrefs } = ctx;
  const {
    settingsDraft, setSettingsDraft,
    newDirectoryLabel, setNewDirectoryLabel,
    newDirectoryPath, setNewDirectoryPath,
    handleAddDirectory,
    handleToggleDirectory,
    handleRemoveDirectory,
    handleUpdateDirectoryPath,
    pickDirectory,
    pickFolder,
    saveSettingsPatch,
    handleRestartServer,
  } = ctx.settings;
  return <SettingsTab
    terms={workspace.settings}
    appVersion={workspace.system.appVersion || undefined}
    hostSystem={workspace.system}
    cacheLabel={ctx.loadedModelCacheLabel}
    settingsDraft={settingsDraft}
    onSettingsDraftChange={setSettingsDraft}
    newDirectoryLabel={newDirectoryLabel}
    onNewDirectoryLabelChange={setNewDirectoryLabel}
    newDirectoryPath={newDirectoryPath}
    onNewDirectoryPathChange={setNewDirectoryPath}
    onPickFolder={pickFolder}
    onSaveSettingsPatch={saveSettingsPatch}
    onPickDirectory={pickDirectory}
    onAddDirectory={handleAddDirectory}
    onUpdateDirectoryPath={handleUpdateDirectoryPath}
    onToggleDirectory={handleToggleDirectory}
    onRemoveDirectory={handleRemoveDirectory}
    serverLocalhostUrl={workspace.server.localhostUrl}
    serverPort={workspace.server.port}
    loadedModelName={workspace.runtime.loadedModel?.name}
    apiToken={apiToken}
    sidebarMode={sidebarPrefs.mode}
    onSidebarModeChange={sidebarPrefs.setMode}
    sidebarKeepAllOpen={sidebarPrefs.keepAllOpen}
    onSidebarKeepAllOpenChange={sidebarPrefs.setKeepAllOpen}
    showExperimentalTabs={sidebarPrefs.showExperimentalTabs}
    onShowExperimentalTabsChange={sidebarPrefs.setShowExperimentalTabs}
    uiScale={uiScalePrefs.uiScale}
    onUiScaleChange={uiScalePrefs.setUiScale}
    backendOnline={backendOnline}
    onRestartServer={() => void handleRestartServer()}
    busyAction={busyAction}
    onOpenExternalUrl={(url) => void ctx.handleOpenExternalUrl(url)}
  />;
}

export function FineTuningView({ ctx }: { ctx: AppTabContext }) {
  return <FineTuningTab backendOnline={ctx.backendOnline} />;
}
