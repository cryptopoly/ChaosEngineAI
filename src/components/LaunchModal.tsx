import { useTranslation } from "react-i18next";
import { ModelLaunchModal } from "./ModelLaunchModal";
import type { LaunchPreferences, LoadedModel, PreviewMetrics, StrategyInstallLog, SystemStats } from "../types";
import type { ChatModelOption } from "../types/chat";
import type { MtplxJobState } from "../api";
import type { TensorfoldLaunchControls } from "./tensorfoldSupport";

export interface PendingLaunch {
  action: "chat" | "server" | "thread";
  preselectedKey?: string;
}

export interface LaunchModalProps {
  pendingLaunch: PendingLaunch | null;
  launchModelSearch: string;
  libraryChatOptions: ChatModelOption[];
  threadModelOptions: ChatModelOption[];
  launchSettings: LaunchPreferences;
  preview: PreviewMetrics;
  availableMemoryGb: number;
  totalMemoryGb: number;
  gpuVramTotalGb?: number | null;
  availableCacheStrategies: SystemStats["availableCacheStrategies"] | undefined;
  dflashInfo?: SystemStats["dflash"];
  installingPackage: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  turboInstalled?: boolean;
  mtplxSystemInfo?: SystemStats["mtplx"];
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  tensorfold?: TensorfoldLaunchControls;
  /** FU-056 follow-up: hide MTPLX block on non-Apple-Silicon hosts. */
  isAppleSilicon?: boolean;
  onPendingLaunchChange: (value: PendingLaunch | null | ((prev: PendingLaunch | null) => PendingLaunch | null)) => void;
  onLaunchModelSearchChange: (value: string) => void;
  onLaunchSettingChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K]) => void;
  onConfirmLaunch: (selectedKey: string) => void;
  onInstallPackage: (strategyId: string) => void;
  /** The model loaded now (CHAT-11): Load for Chat / Server on it reloads only when the settings differ. */
  loadedModel?: LoadedModel | null;
  /** Opens Chat Models, from the window that has no model to pick. */
  onBrowseModels?: () => void;
}

export function LaunchModal({
  pendingLaunch,
  launchModelSearch,
  libraryChatOptions,
  threadModelOptions,
  launchSettings,
  preview,
  availableMemoryGb,
  totalMemoryGb,
  gpuVramTotalGb,
  availableCacheStrategies,
  dflashInfo,
  installingPackage,
  installLogs,
  turboInstalled,
  mtplxSystemInfo,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfold,
  isAppleSilicon = false,
  onPendingLaunchChange,
  onLaunchModelSearchChange,
  onLaunchSettingChange,
  onConfirmLaunch,
  onInstallPackage,
  loadedModel = null,
  onBrowseModels,
}: LaunchModalProps) {
  const { t } = useTranslation("common");
  if (!pendingLaunch) return null;
  const actionLabel = pendingLaunch.action === "thread"
    ? t("launchModal.startChat", { defaultValue: "Start chat" })
    : pendingLaunch.action === "chat"
      ? t("launchModal.loadForChat", { defaultValue: "Load for Chat" })
      : t("launchModal.loadForServer", { defaultValue: "Load for Server" });
  // Prefer local library, but if the caller preselected a catalog key
  // (e.g. the Discover Chat/Server buttons pass `catalog:${variant.id}`)
  // or the library is empty, fall back to the combined set so the
  // preselection actually resolves.
  const preselectedIsCatalog = pendingLaunch.preselectedKey?.startsWith("catalog:") ?? false;
  const localOptions =
    preselectedIsCatalog || libraryChatOptions.length === 0
      ? threadModelOptions
      : libraryChatOptions;
  const selectedLaunchKey = pendingLaunch.preselectedKey ?? localOptions[0]?.key ?? "";
  const setSelectedLaunchKey = (key: string) => onPendingLaunchChange((prev) => prev ? { ...prev, preselectedKey: key } : null);

  return (
    <ModelLaunchModal
      open
      title={t("launchModal.title", { defaultValue: "Select model" })}
      confirmLabel={actionLabel}
      selectedKey={selectedLaunchKey}
      collapseOnOpen={Boolean(pendingLaunch.preselectedKey)}
      search={launchModelSearch}
      options={localOptions}
      settings={launchSettings}
      preview={preview}
      availableMemoryGb={availableMemoryGb}
      totalMemoryGb={totalMemoryGb}
      gpuVramTotalGb={gpuVramTotalGb}
      availableCacheStrategies={availableCacheStrategies}
      dflashInfo={dflashInfo}
      installingPackage={installingPackage}
      installLogs={installLogs}
      turboInstalled={turboInstalled}
      mtplxSystemInfo={mtplxSystemInfo}
      onInstallMtplx={onInstallMtplx}
      installingMtplx={installingMtplx}
      mtplxJob={mtplxJob}
      tensorfold={tensorfold}
      isAppleSilicon={isAppleSilicon}
      onSelectedKeyChange={setSelectedLaunchKey}
      onSearchChange={onLaunchModelSearchChange}
      onSettingChange={onLaunchSettingChange}
      onConfirm={onConfirmLaunch}
      onClose={() => onPendingLaunchChange(null)}
      onInstallPackage={onInstallPackage}
      loadedModel={pendingLaunch.action === "thread" ? null : loadedModel}
      onBrowseModels={onBrowseModels}
    />
  );
}
