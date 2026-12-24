import { useEffect, useState, type SetStateAction } from "react";
import { useTranslation } from "react-i18next";
import { AppearancePanel } from "./AppearancePanel";
import { IntegrationsSection } from "./IntegrationsSection";
import { ProvidersSection } from "./ProvidersSection";
import { StorageSection } from "./StorageSection";
import { SkillsPanel } from "./SkillsPanel";
import { CleanupPanel } from "./CleanupPanel";
import { AcceleratorsPanel, DiagnosticsPanel, DiskUsagePanel } from "./DiagnosticsPanel";
import { LanguagePanel } from "./LanguagePanel";
import { tabKeyTarget } from "../../utils/keyboard";
import { onSettingsSectionRequest, requestedSettingsSection, type SettingsSectionId } from "./settingsSection";
import { TermsDialog } from "../terms/TermsOfUse";
import type { TermsSettings } from "../terms/termsLogic";
import { AboutPanel } from "./AboutPanel";
import type { SettingsDraft } from "../../types/chat";
import type { SaveSettingsPatch } from "./settingsPatch";
import type { SidebarMode } from "../../types";
import type { SystemStats } from "../../types/system";
import type { UiScale } from "../../hooks";
import "./settings.css";

export interface SettingsTabProps {
  terms?: TermsSettings | null;
  /** Shown in General > About. */
  appVersion?: string;
  settingsDraft: SettingsDraft;
  onSettingsDraftChange: (action: SetStateAction<SettingsDraft>) => void;
  newDirectoryLabel: string;
  onNewDirectoryLabelChange: (label: string) => void;
  newDirectoryPath: string;
  onNewDirectoryPathChange: (path: string) => void;
  /** The native folder picker (data and delivery folders); ``null`` when cancelled. */
  onPickFolder: () => Promise<string | null>;
  /** Save some settings now; throws the refusal (SHELL-5: Settings save each change at once). */
  onSaveSettingsPatch: SaveSettingsPatch;
  onPickDirectory: (currentPath?: string) => Promise<string | null>;
  onAddDirectory: () => Promise<unknown> | undefined;
  onUpdateDirectoryPath: (directoryId: string, nextPath: string) => Promise<unknown>;
  onToggleDirectory: (directoryId: string) => Promise<unknown>;
  onRemoveDirectory: (directoryId: string) => Promise<unknown>;
  serverLocalhostUrl: string | undefined;
  serverPort: number;
  loadedModelName: string | undefined;
  apiToken: string | null;
  sidebarMode: SidebarMode;
  onSidebarModeChange: (mode: SidebarMode) => void;
  sidebarKeepAllOpen: boolean;
  onSidebarKeepAllOpenChange: (value: boolean) => void;
  /** "Show experimental tabs" (off by default; remembered with the sidebar preferences). */
  showExperimentalTabs?: boolean;
  onShowExperimentalTabsChange?: (value: boolean) => void;
  uiScale: UiScale;
  onUiScaleChange: (scale: UiScale) => void;
  // Diagnostics subtab needs the same online/restart wiring the rest of
  // the app uses — backendOnline gates the Refresh button, onRestartServer
  // triggers the Tauri restart command after a Re-extract runtime action.
  backendOnline: boolean;
  /** The host, so the Accelerators list shows only what this hardware can run. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
  /** Cache strategy of the loaded model (or of the next launch), shown with the platform in Diagnostics. */
  cacheLabel?: string;
  onRestartServer: () => void;
  busyAction: string | null;
  onOpenExternalUrl: (url: string) => void;
}

// The Settings page used to be one long stack of seven panels — Appearance,
// Data Directory, Delivery Folders, Model Directories, Remote Providers,
// Hugging Face, and Integrations — which felt squished on the 2-column grid
// and forced users to scroll past unrelated controls to reach the one they
// wanted. We now group those panels into four logical sections and navigate
// between them with a horizontal sub-tab bar. (We tried matching the user's
// ``sidebarMode`` preference with a side-menu variant for collapsible users
// but it felt clunky at the viewport widths this app runs at — tabs always,
// for Settings only.)

interface SettingsSectionDef {
  id: SettingsSectionId;
  labelKey: string;
  labelDefault: string;
}

const SETTINGS_SECTIONS: SettingsSectionDef[] = [
  { id: "general", labelKey: "settingsTab.sections.general", labelDefault: "General" },
  { id: "storage", labelKey: "settingsTab.sections.storage", labelDefault: "Storage" },
  { id: "providers", labelKey: "settingsTab.sections.providers", labelDefault: "Providers" },
  { id: "integrations", labelKey: "settingsTab.sections.integrations", labelDefault: "Integrations" },
  { id: "skills", labelKey: "settingsTab.sections.skills", labelDefault: "Skills" },
  { id: "diagnostics", labelKey: "settingsTab.sections.diagnostics", labelDefault: "Diagnostics" },
  { id: "accelerators", labelKey: "settingsTab.sections.accelerators", labelDefault: "Accelerators" },
  { id: "disk", labelKey: "settingsTab.sections.disk", labelDefault: "Disk usage" },
];

export function SettingsTab({
  terms,
  settingsDraft,
  onSettingsDraftChange,
  newDirectoryLabel,
  onNewDirectoryLabelChange,
  newDirectoryPath,
  onNewDirectoryPathChange,
  onPickFolder,
  onSaveSettingsPatch,
  onPickDirectory,
  onAddDirectory,
  onUpdateDirectoryPath,
  onToggleDirectory,
  onRemoveDirectory,
  serverLocalhostUrl,
  serverPort,
  loadedModelName,
  apiToken,
  sidebarMode,
  onSidebarModeChange,
  sidebarKeepAllOpen,
  onSidebarKeepAllOpenChange,
  showExperimentalTabs = false,
  onShowExperimentalTabsChange,
  uiScale,
  onUiScaleChange,
  backendOnline,
  hostSystem,
  cacheLabel,
  onRestartServer,
  busyAction,
  appVersion,
  onOpenExternalUrl,
}: SettingsTabProps) {
  const { t } = useTranslation("common");
  // Section selection lives in component state because it's purely a UI
  // concern — there's no need to thread it through the App-level workspace
  // or persist it across reloads (the user lands on "General" each time,
  // which matches the macOS Settings idiom of opening to the first pane).
  const [activeSection, setActiveSection] = useState<SettingsSectionId>(() => requestedSettingsSection() ?? "general");
  useEffect(() => onSettingsSectionRequest(setActiveSection), []);
  const [readingTerms, setReadingTerms] = useState(false);

  const generalPanels = (
    <div className="content-grid settings-section-grid">
      <AppearancePanel
        sidebarMode={sidebarMode}
        onSidebarModeChange={onSidebarModeChange}
        sidebarKeepAllOpen={sidebarKeepAllOpen}
        onSidebarKeepAllOpenChange={onSidebarKeepAllOpenChange}
        showExperimentalTabs={showExperimentalTabs}
        onShowExperimentalTabsChange={onShowExperimentalTabsChange}
        uiScale={uiScale}
        onUiScaleChange={onUiScaleChange}
      />
      <LanguagePanel
        settingsDraft={settingsDraft}
        onSettingsDraftChange={onSettingsDraftChange}
        onSaveSettingsPatch={onSaveSettingsPatch}
      />
      <AboutPanel appVersion={appVersion} terms={terms} onReadTerms={() => setReadingTerms(true)} onOpenExternalUrl={onOpenExternalUrl} />
      {readingTerms ? <TermsDialog mode="read" onClose={() => setReadingTerms(false)} /> : null}
    </div>
  );

  const storagePanels = (
    <StorageSection
      settingsDraft={settingsDraft}
      newDirectoryLabel={newDirectoryLabel}
      onNewDirectoryLabelChange={onNewDirectoryLabelChange}
      newDirectoryPath={newDirectoryPath}
      onNewDirectoryPathChange={onNewDirectoryPathChange}
      onPickFolder={onPickFolder}
      onSaveSettingsPatch={onSaveSettingsPatch}
      onPickDirectory={onPickDirectory}
      onAddDirectory={onAddDirectory}
      onUpdateDirectoryPath={onUpdateDirectoryPath}
      onToggleDirectory={onToggleDirectory}
      onRemoveDirectory={onRemoveDirectory}
      backendOnline={backendOnline}
      onRestartServer={onRestartServer}
      busyAction={busyAction}
      platform={hostSystem?.platform}
      onOpenExternalUrl={onOpenExternalUrl}
    />
  );

  const providerPanels = (
    <ProvidersSection settingsDraft={settingsDraft} onSettingsDraftChange={onSettingsDraftChange} onSaveSettingsPatch={onSaveSettingsPatch} />
  );

  const integrationPanels = (
    <IntegrationsSection
      backendOnline={backendOnline}
      serverLocalhostUrl={serverLocalhostUrl}
      serverPort={serverPort}
      loadedModelName={loadedModelName}
      apiToken={apiToken}
    />
  );

  // Keep this dispatch exhaustive — TypeScript's ``SettingsSectionId``
  // discriminant makes it a compile error to forget a branch when we add a
  // new section.
  const diagnosticsPanels = (
    <DiagnosticsPanel
      backendOnline={backendOnline}
      hostSystem={hostSystem}
      cacheLabel={cacheLabel}
      onRestartServer={onRestartServer}
      busyAction={busyAction}
    />
  );

  const sectionContent =
    activeSection === "general"
      ? generalPanels
      : activeSection === "storage"
        ? storagePanels
        : activeSection === "providers"
          ? providerPanels
          : activeSection === "integrations"
            ? integrationPanels
            : activeSection === "skills"
              ? <div className="content-grid settings-section-grid skills-section"><SkillsPanel backendOnline={backendOnline} /></div>
            : activeSection === "accelerators"
              ? <AcceleratorsPanel backendOnline={backendOnline} hostSystem={hostSystem} />
              : activeSection === "disk"
                ? (
                  // One scrolling column at natural heights: as two flex children of .settings-content the panels
                  // split the height, leaving Disk usage half empty and Clean up scrolling in a small box (S-N).
                  <div className="settings-disk-stack">
                    <DiskUsagePanel backendOnline={backendOnline} />
                    <CleanupPanel backendOnline={backendOnline} />
                  </div>
                )
                : diagnosticsPanels;

  // Horizontal sub-tab bar, always — the vertical side-menu variant we
  // tried originally felt clunky at the viewport widths this app runs at
  // (too much wasted horizontal space for four shortish labels). The
  // app-wide ``sidebarMode`` preference still controls the top-level
  // sidebar, but Settings always uses tabs regardless; the hint line on
  // each section lives in the panel subtitles instead.
  //
  // The inner body is a bare ``settings-content`` frame — each section
  // brings its own wrapper. Every section is one column of one width
  // (settings.css, UX declutter phase 8).
  return (
    <div className="settings-layout">
      <div
        className="subtab-bar settings-subtab-bar"
        role="tablist"
        aria-label={t("settingsTab.sectionsAria", { defaultValue: "Settings sections" })}
      >
        {SETTINGS_SECTIONS.map((section, index) => {
          const isActive = section.id === activeSection;
          return (
            <button
              key={section.id}
              type="button"
              role="tab"
              id={`settings-tab-${section.id}`}
              aria-selected={isActive}
              aria-controls="settings-tabpanel"
              tabIndex={isActive ? 0 : -1}
              className={isActive ? "subtab active" : "subtab"}
              onClick={() => setActiveSection(section.id)}
              onKeyDown={(event) => {
                // Roving focus: one Tab stop for the bar, arrows (and Home / End) move between sections.
                const next = tabKeyTarget(index, SETTINGS_SECTIONS.length, event.key);
                if (next === null) return;
                event.preventDefault();
                setActiveSection(SETTINGS_SECTIONS[next].id);
                event.currentTarget.parentElement?.querySelectorAll<HTMLElement>('[role="tab"]')[next]?.focus();
              }}
            >
              {t(section.labelKey, { defaultValue: section.labelDefault })}
            </button>
          );
        })}
      </div>
      <div
        className="settings-content"
        id="settings-tabpanel"
        role="tabpanel"
        aria-labelledby={`settings-tab-${activeSection}`}
      >
        {sectionContent}
      </div>
    </div>
  );
}
