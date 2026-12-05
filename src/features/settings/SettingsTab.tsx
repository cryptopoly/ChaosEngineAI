import { useState, type SetStateAction } from "react";
import { RevealSecretButton } from "../../components/RevealSecretButton";
import { maskSecretsIn } from "../../utils/secretMask";
import { useTranslation } from "react-i18next";
import { updateSettings } from "../../api";
import { Panel } from "../../components/Panel";
import { AgentAccessPanel } from "./AgentAccessPanel";
import { SkillsPanel } from "./SkillsPanel";
import { CleanupPanel } from "./CleanupPanel";
import { AcceleratorsPanel, DiagnosticsPanel, DiskUsagePanel } from "./DiagnosticsPanel";
import { LanguagePanel } from "./LanguagePanel";
import { AccessibilityPanel } from "./AccessibilityPanel";
import { TermsDialog, TermsOfUsePanel } from "../terms/TermsOfUse";
import type { TermsSettings } from "../terms/termsLogic";
import { ModelStoragePanel } from "./ModelStoragePanel";
import { UpdatesPanel } from "./UpdatesPanel";
import type { SettingsDraft } from "../../types/chat";
import type { SidebarMode } from "../../types";
import type { SystemStats } from "../../types/system";
import { UI_SCALES, type UiScale } from "../../hooks";

export interface SettingsTabProps {
  terms?: TermsSettings | null;
  settingsDraft: SettingsDraft;
  onSettingsDraftChange: (action: SetStateAction<SettingsDraft>) => void;
  newDirectoryLabel: string;
  onNewDirectoryLabelChange: (label: string) => void;
  newDirectoryPath: string;
  onNewDirectoryPathChange: (path: string) => void;
  onPickDataDirectory: () => void;
  onPickImageOutputsDirectory: () => void;
  onPickVideoOutputsDirectory: () => void;
  onSaveSettings: () => void;
  onPickDirectory: (currentPath?: string) => Promise<string | null>;
  onAddDirectory: () => void;
  onUpdateDirectoryPath: (directoryId: string, nextPath: string) => void;
  onToggleDirectory: (directoryId: string) => void;
  onRemoveDirectory: (directoryId: string) => void;
  onCopyText: (text: string) => void;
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
type SettingsSectionId = "general" | "storage" | "providers" | "integrations" | "skills" | "diagnostics" | "accelerators" | "disk";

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
  onPickDataDirectory,
  onPickImageOutputsDirectory,
  onPickVideoOutputsDirectory,
  onSaveSettings,
  onPickDirectory,
  onAddDirectory,
  onUpdateDirectoryPath,
  onToggleDirectory,
  onRemoveDirectory,
  onCopyText,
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
}: SettingsTabProps) {
  const { t } = useTranslation("common");
  const integrationApiToken = apiToken ?? "<chaosengine-api-token>";
  // The key in the integration snippets is masked on screen until Reveal; Copy copies the real snippet.
  const [revealIntegrationKey, setRevealIntegrationKey] = useState(false);
  // Section selection lives in component state because it's purely a UI
  // concern — there's no need to thread it through the App-level workspace
  // or persist it across reloads (the user lands on "General" each time,
  // which matches the macOS Settings idiom of opening to the first pane).
  const [activeSection, setActiveSection] = useState<SettingsSectionId>("general");
  const [readingTerms, setReadingTerms] = useState(false);
  // Saving with an empty token field keeps the stored token, so removing it is its own action.
  const [removingHfToken, setRemovingHfToken] = useState(false);
  const [hfTokenError, setHfTokenError] = useState<string | null>(null);
  const removeHfToken = async () => {
    setRemovingHfToken(true);
    setHfTokenError(null);
    try {
      await updateSettings({ huggingFaceToken: "" });
      onSettingsDraftChange((current) => ({
        ...current,
        huggingFaceToken: "",
        hasHuggingFaceToken: false,
        huggingFaceTokenMasked: "",
      }));
    } catch (err) {
      setHfTokenError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemovingHfToken(false);
    }
  };

  // Resolve the effective paths for the delivery folders so we can show the
  // real value in each input rather than a placeholder-flavoured hint. The
  // frontend doesn't expand ``~`` — we leave that for the backend — so the
  // user sees the same shape the backend prints in logs. When the user
  // hasn't set an override we mark the row with a small "default" tag so
  // it's unambiguous whether the path is inherited or explicit.
  const effectiveDataDirectory = settingsDraft.dataDirectory || "~/.chaosengine";
  const imagesOutputsOverride = (settingsDraft.imageOutputsDirectory ?? "").trim();
  const videosOutputsOverride = (settingsDraft.videoOutputsDirectory ?? "").trim();
  const effectiveImagesOutputs = imagesOutputsOverride || `${effectiveDataDirectory}/images/outputs`;
  const effectiveVideosOutputs = videosOutputsOverride || `${effectiveDataDirectory}/videos/outputs`;

  const generalPanels = (
    <div className="content-grid settings-section-grid">
      <Panel
        title={t("settingsTab.appearance.title", { defaultValue: "Appearance" })}
        subtitle={t("settingsTab.appearance.subtitle", {
          defaultValue:
            "Choose how the sidebar organises grouped tabs. Switches are instant and remembered across restarts.",
        })}
      >
        <div className="control-stack">
          <div
            className="segmented"
            role="radiogroup"
            aria-label={t("settingsTab.appearance.sidebarStyleAria", { defaultValue: "Sidebar style" })}
          >
            <button
              type="button"
              role="radio"
              aria-checked={sidebarMode === "collapsible"}
              className={sidebarMode === "collapsible" ? "segment active" : "segment"}
              onClick={() => onSidebarModeChange("collapsible")}
            >
              {t("settingsTab.appearance.sidebarCollapsible", { defaultValue: "Collapsible" })}
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={sidebarMode === "tabs"}
              className={sidebarMode === "tabs" ? "segment active" : "segment"}
              onClick={() => onSidebarModeChange("tabs")}
            >
              {t("settingsTab.appearance.sidebarTabs", { defaultValue: "Tabs" })}
            </button>
          </div>
          <p className="help-text">
            <strong>{t("settingsTab.appearance.sidebarCollapsible", { defaultValue: "Collapsible" })}</strong>{" "}
            {t("settingsTab.appearance.sidebarCollapsibleHelp", {
              defaultValue:
                "shows all groups expanded with children listed inline — one click per destination.",
            })}{" "}
            <strong>{t("settingsTab.appearance.sidebarTabs", { defaultValue: "Tabs" })}</strong>{" "}
            {t("settingsTab.appearance.sidebarTabsHelp", {
              defaultValue:
                "keeps the sidebar compact: groups behave like single buttons that jump to their last-used tab, with a sub-tab bar above the content.",
            })}
          </p>
          <label className="check-row">
            <input
              type="checkbox"
              checked={sidebarKeepAllOpen}
              onChange={(event) => onSidebarKeepAllOpenChange(event.target.checked)}
            />
            {t("settingsTab.appearance.keepGroupsOpen", { defaultValue: "Keep all sidebar groups open" })}
          </label>
          <p className="muted-text">
            {t("settingsTab.appearance.keepGroupsOpenHelp", {
              defaultValue:
                "Off by default: only the group you are working in stays open. Turn it on to keep every group expanded.",
            })}
          </p>
          <label className="check-row">
            <input
              type="checkbox"
              data-testid="show-experimental-tabs"
              checked={showExperimentalTabs}
              onChange={(event) => onShowExperimentalTabsChange?.(event.target.checked)}
            />
            {t("settingsTab.appearance.showExperimentalTabs", { defaultValue: "Show experimental tabs" })}
          </label>
          <p className="muted-text">
            {t("settingsTab.appearance.showExperimentalTabsHelp", {
              defaultValue:
                "Off by default. Lists pages that are not finished yet in the sidebar. Their pages and routes stay either way.",
            })}
          </p>
          <div className="field">
            <span id="settings-ui-scale-label">
              {t("settingsTab.appearance.uiScaleAria", { defaultValue: "UI scale" })}
            </span>
            <div
              className="segmented"
              role="radiogroup"
              aria-labelledby="settings-ui-scale-label"
            >
              {UI_SCALES.map((scale) => (
                <button
                  key={scale}
                  type="button"
                  role="radio"
                  aria-checked={uiScale === scale}
                  className={uiScale === scale ? "segment active" : "segment"}
                  onClick={() => onUiScaleChange(scale)}
                >
                  {Math.round(scale * 100)}%
                </button>
              ))}
            </div>
          </div>
          <p className="help-text">
            {t("settingsTab.appearance.uiScaleHelp", {
              defaultValue:
                "UI scale changes the app chrome density immediately. Media previews keep their own aspect-ratio sizing.",
            })}
          </p>
        </div>
      </Panel>
      <LanguagePanel
        settingsDraft={settingsDraft}
        onSettingsDraftChange={onSettingsDraftChange}
        onCopyText={onCopyText}
      />
      <AccessibilityPanel />
      <UpdatesPanel />
      <TermsOfUsePanel settings={terms} onRead={() => setReadingTerms(true)} />
      {readingTerms ? <TermsDialog mode="read" onClose={() => setReadingTerms(false)} /> : null}
    </div>
  );

  // Show a "default" badge beside the path when the user hasn't set an
  // override so it's unambiguous whether the row is inherited from the data
  // directory or explicit. The data directory itself also gets a default
  // marker when it's empty (the fallback path is shown in the input).
  const dataDirectoryIsDefault = !settingsDraft.dataDirectory?.trim();
  const imagesOutputsIsDefault = !imagesOutputsOverride;
  const videosOutputsIsDefault = !videosOutputsOverride;

  const storagePanels = (
    <div className="settings-storage-grid">
      <div className="settings-storage-col">
        <Panel
          title={t("settingsTab.dataDirectory.title", { defaultValue: "Data Directory" })}
          subtitle={t("settingsTab.dataDirectory.subtitle", {
            defaultValue:
              "Where ChaosEngineAI stores chats, settings, benchmark runs, documents, workspaces, prompts and film projects. Change to a cloud-synced folder (Dropbox, iCloud) to back up or share across machines. API keys and the agent access token stay in your user profile.",
          })}
        >
          <div className="control-stack">
            <div className="directory-add-row">
              <input
                className="text-input directory-add-path mono-text"
                type="text"
                readOnly
                value={effectiveDataDirectory}
              />
              {dataDirectoryIsDefault ? (
                <span className="badge muted">
                  {t("settingsTab.badges.default", { defaultValue: "default" })}
                </span>
              ) : null}
              <button className="secondary-button" type="button" onClick={() => void onPickDataDirectory()}>
                {t("settingsTab.dataDirectory.browseButton", { defaultValue: "Browse..." })}
              </button>
              <button
                className="secondary-button"
                type="button"
                disabled={dataDirectoryIsDefault}
                onClick={() => onSettingsDraftChange((current) => ({ ...current, dataDirectory: "" }))}
              >
                {t("settingsTab.dataDirectory.resetButton", { defaultValue: "Reset to default" })}
              </button>
            </div>
            <p className="help-text">
              {t("settingsTab.dataDirectory.helpText", {
                defaultValue:
                  "Changes take effect after the backend restarts. Chats, settings, documents, workspaces, prompts and film projects (with their clips) are copied to the new place; the old files are left in place. Generated images and videos, film exports and model files are not copied: they stay in the old folder, and the restart prompt lists them.",
              })}
            </p>
          </div>
        </Panel>
        <Panel
          title={t("settingsTab.deliveryFolders.title", { defaultValue: "Delivery Folders" })}
          subtitle={t("settingsTab.deliveryFolders.subtitle", {
            defaultValue:
              "Where newly generated images and videos land. Override the defaults to drop finished renders straight into a client folder, Dropbox sync, or an external SSD.",
          })}
        >
          <div className="control-stack">
            <div className="field-label-row">
              <label className="field-label">
                {t("settingsTab.deliveryFolders.imagesLabel", { defaultValue: "Images" })}
              </label>
              {imagesOutputsIsDefault ? (
                <span className="badge muted">
                  {t("settingsTab.badges.default", { defaultValue: "default" })}
                </span>
              ) : null}
            </div>
            <div className="directory-add-row">
              <input
                className="text-input directory-add-path mono-text"
                type="text"
                readOnly
                value={effectiveImagesOutputs}
              />
              <button className="secondary-button" type="button" onClick={() => void onPickImageOutputsDirectory()}>
                {t("settingsTab.deliveryFolders.browseButton", { defaultValue: "Browse..." })}
              </button>
              <button
                className="secondary-button"
                type="button"
                disabled={imagesOutputsIsDefault}
                onClick={() => onSettingsDraftChange((current) => ({ ...current, imageOutputsDirectory: "" }))}
              >
                {t("settingsTab.deliveryFolders.resetButton", { defaultValue: "Reset to default" })}
              </button>
            </div>
            <div className="field-label-row">
              <label className="field-label">
                {t("settingsTab.deliveryFolders.videosLabel", { defaultValue: "Videos" })}
              </label>
              {videosOutputsIsDefault ? (
                <span className="badge muted">
                  {t("settingsTab.badges.default", { defaultValue: "default" })}
                </span>
              ) : null}
            </div>
            <div className="directory-add-row">
              <input
                className="text-input directory-add-path mono-text"
                type="text"
                readOnly
                value={effectiveVideosOutputs}
              />
              <button className="secondary-button" type="button" onClick={() => void onPickVideoOutputsDirectory()}>
                {t("settingsTab.deliveryFolders.browseButton", { defaultValue: "Browse..." })}
              </button>
              <button
                className="secondary-button"
                type="button"
                disabled={videosOutputsIsDefault}
                onClick={() => onSettingsDraftChange((current) => ({ ...current, videoOutputsDirectory: "" }))}
              >
                {t("settingsTab.deliveryFolders.resetButton", { defaultValue: "Reset to default" })}
              </button>
            </div>
            <p className="help-text">
              {t("settingsTab.deliveryFolders.helpText", {
                defaultValue:
                  "New artifacts go to the folder you pick right away — no backend restart needed. Existing renders stay where they were written. Reset returns the row to the default under the Data Directory.",
              })}
            </p>
          </div>
        </Panel>
        <ModelStoragePanel
          backendOnline={backendOnline}
          onRestartServer={onRestartServer}
          busyAction={busyAction}
          onPickDirectory={onPickDirectory}
        />
      </div>
      <Panel
        title={t("settingsTab.modelDirectories.title", { defaultValue: "Model Directories" })}
        subtitle={t("settingsTab.modelDirectories.subtitle", {
          defaultValue:
            "Add the folders ChaosEngineAI should scan for local models, including custom paths and shared model directories.",
        })}
        actions={
          <button className="primary-button" type="button" onClick={() => void onSaveSettings()}>
            {t("settingsTab.modelDirectories.saveButton", { defaultValue: "Save settings" })}
          </button>
        }
      >
        <div className="control-stack directory-stack">
          <div className="directory-add-row">
            <input
              className="text-input directory-add-label"
              type="text"
              placeholder={t("settingsTab.modelDirectories.labelPlaceholder", {
                defaultValue: "Label (e.g. Shared models)",
              })}
              value={newDirectoryLabel}
              onChange={(event) => onNewDirectoryLabelChange(event.target.value)}
            />
            <input
              className="text-input directory-add-path"
              type="text"
              placeholder="~/AI_Models"
              value={newDirectoryPath}
              onChange={(event) => onNewDirectoryPathChange(event.target.value)}
            />
            <button
              className="secondary-button"
              type="button"
              onClick={async () => {
                const picked = await onPickDirectory(newDirectoryPath);
                if (picked) {
                  onNewDirectoryPathChange(picked);
                  if (!newDirectoryLabel.trim()) {
                    const leaf = picked.split(/[\\/]/).filter(Boolean).pop();
                    if (leaf) onNewDirectoryLabelChange(leaf);
                  }
                }
              }}
            >
              {t("settingsTab.modelDirectories.browseButton", { defaultValue: "Browse…" })}
            </button>
            <button className="secondary-button" type="button" onClick={onAddDirectory}>
              {t("settingsTab.modelDirectories.addButton", { defaultValue: "Add" })}
            </button>
          </div>
          <div className="list scrollable-list directory-list">
            {settingsDraft.modelDirectories.map((directory) => (
              <div className="list-row directory-row" key={directory.id}>
                <div className="directory-row-info">
                  <strong>{directory.label}</strong>
                  <p className="mono-text">{directory.path}</p>
                </div>
                <div className="directory-row-actions">
                  <span className={`badge ${directory.exists ? "success" : "warning"}`}>
                    {directory.exists
                      ? t("settingsTab.modelDirectories.foundBadge", { defaultValue: "Found" })
                      : t("settingsTab.modelDirectories.missingBadge", { defaultValue: "Missing" })}
                  </span>
                  <span className="badge muted">
                    {t("settingsTab.modelDirectories.modelCount", {
                      defaultValue: "{count, plural, one {# model} other {# models}}",
                      count: directory.modelCount ?? 0,
                    })}
                  </span>
                  <button
                    className="secondary-button small-button"
                    type="button"
                    onClick={async () => {
                      const picked = await onPickDirectory(directory.path);
                      if (picked) onUpdateDirectoryPath(directory.id, picked);
                    }}
                  >
                    {t("settingsTab.modelDirectories.changeButton", { defaultValue: "Change…" })}
                  </button>
                  <button className="secondary-button small-button" type="button" onClick={() => onToggleDirectory(directory.id)}>
                    {directory.enabled
                      ? t("settingsTab.modelDirectories.disableButton", { defaultValue: "Disable" })
                      : t("settingsTab.modelDirectories.enableButton", { defaultValue: "Enable" })}
                  </button>
                  {directory.source === "user" ? (
                    <button className="secondary-button small-button" type="button" onClick={() => onRemoveDirectory(directory.id)}>
                      {t("settingsTab.modelDirectories.removeButton", { defaultValue: "Remove" })}
                    </button>
                  ) : null}
                </div>
              </div>
            ))}
          </div>
        </div>
      </Panel>
    </div>
  );

  const providerPanels = (
    <div className="content-grid settings-section-grid">
      <Panel
        title={t("settingsTab.providers.title", { defaultValue: "Remote Providers" })}
        subtitle={t("settingsTab.providers.subtitle", {
          defaultValue:
            "Use a cloud API that speaks the OpenAI format when no local model is loaded. Keys are stored on this computer, in your user profile (secrets.json), not in the data folder.",
        })}
        actions={
          <button className="secondary-button" type="button" onClick={() => {
            const id = `remote-${Date.now()}`;
            onSettingsDraftChange((c) => ({
              ...c,
              remoteProviders: [...(c.remoteProviders ?? []), { id, label: "New Provider", apiBase: "https://api.openai.com/v1", apiKey: "", model: "gpt-4o-mini" }],
            }));
          }}>
            {t("settingsTab.providers.addButton", { defaultValue: "+ Add Provider" })}
          </button>
        }
      >
        <div className="control-stack">
          {(settingsDraft.remoteProviders ?? []).length === 0 ? (
            <p className="empty-state">
              {t("settingsTab.providers.emptyState", {
                defaultValue: "No remote providers configured. Add one to use cloud models as a fallback.",
              })}
            </p>
          ) : null}
          {(settingsDraft.remoteProviders ?? []).map((provider, idx) => (
            <div key={provider.id} className="remote-provider-card">
              <div className="field-grid">
                <label>
                  {t("settingsTab.providers.labelField", { defaultValue: "Label" })}
                  <input
                    className="text-input"
                    type="text"
                    value={provider.label}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], label: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.modelField", { defaultValue: "Model name" })}
                  <input
                    className="text-input"
                    type="text"
                    value={provider.model}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], model: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.apiBaseField", { defaultValue: "API base URL (must be HTTPS)" })}
                  <input
                    className="text-input"
                    type="url"
                    placeholder="https://api.openai.com/v1"
                    value={provider.apiBase}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], apiBase: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.apiKeyField", { defaultValue: "API key" })}
                  <input
                    className="text-input"
                    type="password"
                    placeholder={
                      provider.hasApiKey
                        ? provider.apiKeyMasked ||
                          t("settingsTab.providers.apiKeyStoredPlaceholder", {
                            defaultValue: "•••• stored ••••",
                          })
                        : t("settingsTab.providers.apiKeyPlaceholder", { defaultValue: "sk-..." })
                    }
                    value={provider.apiKey ?? ""}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], apiKey: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
              </div>
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => {
                  const next = (settingsDraft.remoteProviders ?? []).filter((_, i) => i !== idx);
                  onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                }}>
                  {t("settingsTab.providers.removeButton", { defaultValue: "Remove" })}
                </button>
              </div>
            </div>
          ))}
          {(settingsDraft.remoteProviders ?? []).length > 0 ? (
            <div className="button-row">
              <button className="primary-button" type="button" onClick={() => void onSaveSettings()}>
                {t("settingsTab.providers.saveButton", { defaultValue: "Save settings" })}
              </button>
            </div>
          ) : null}
        </div>
      </Panel>

      <Panel
        title={t("settingsTab.huggingFace.title", { defaultValue: "Hugging Face" })}
        subtitle={t("settingsTab.huggingFace.subtitle", {
          defaultValue:
            "Required for gated models like Mistral, Llama, Gemma. Get one at huggingface.co/settings/tokens",
        })}
        actions={
          <button className="primary-button" type="button" onClick={() => void onSaveSettings()}>
            {t("settingsTab.huggingFace.saveButton", { defaultValue: "Save settings" })}
          </button>
        }
      >
        <div className="control-stack">
          <label>
            {t("settingsTab.huggingFace.tokenLabel", { defaultValue: "Hugging Face token" })}
            <input
              className="text-input"
              type="password"
              placeholder={
                settingsDraft.hasHuggingFaceToken
                  ? settingsDraft.huggingFaceTokenMasked ||
                    t("settingsTab.huggingFace.tokenStoredPlaceholder", { defaultValue: "•••• stored ••••" })
                  : t("settingsTab.huggingFace.tokenPlaceholder", { defaultValue: "hf_..." })
              }
              value={settingsDraft.huggingFaceToken}
              onChange={(event) =>
                onSettingsDraftChange((c) => ({ ...c, huggingFaceToken: event.target.value }))
              }
            />
          </label>
          {settingsDraft.hasHuggingFaceToken ? (
            <div className="button-row">
              <button
                className="secondary-button"
                type="button"
                disabled={removingHfToken}
                onClick={() => void removeHfToken()}
              >
                {t("settingsTab.huggingFace.removeButton", { defaultValue: "Remove token" })}
              </button>
            </div>
          ) : null}
          {hfTokenError ? <p className="error-text">{hfTokenError}</p> : null}
          <p className="muted-text">
            {t("settingsTab.huggingFace.helpText", {
              defaultValue:
                "Stored on this computer. Used whenever a download needs your Hugging Face account, for example a gated model.",
            })}
          </p>
        </div>
      </Panel>
    </div>
  );

  const integrationPanels = (
    <div className="content-grid settings-section-grid">
      <AgentAccessPanel backendOnline={backendOnline} onCopyText={onCopyText} />
      <Panel
        title={t("settingsTab.integrations.title", { defaultValue: "Integrations" })}
        subtitle={t("settingsTab.integrations.subtitle", {
          defaultValue: "Connect external tools to ChaosEngineAI's OpenAI-compatible API.",
        })}
        className="settings-integrations-panel"
      >
        <div className="control-stack">
          <p className="muted-text">
            {t("settingsTab.integrations.intro", {
              defaultValue: "Use these snippets to connect popular tools to ChaosEngineAI as their LLM backend. The server must be running on",
            })}{" "}
            <span className="mono-text">{serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}</span>.
          </p>
          {apiToken ? (
            <div className="button-row">
              <RevealSecretButton revealed={revealIntegrationKey} onToggle={() => setRevealIntegrationKey((v) => !v)} />
            </div>
          ) : null}
          {[
            { name: "Continue.dev (VS Code)", config: `{\n  "models": [{\n    "title": "ChaosEngineAI",\n    "provider": "openai",\n    "model": "${loadedModelName ?? "current-model"}",\n    "apiBase": "${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}",\n    "apiKey": "${integrationApiToken}"\n  }]\n}` },
            { name: "Goose", config: `# In ~/.config/goose/config.yaml\nGOOSE_PROVIDER: openai\nGOOSE_MODEL: ${loadedModelName ?? "current-model"}\nOPENAI_BASE_URL: ${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}\nOPENAI_API_KEY: ${integrationApiToken}` },
            { name: "Cursor", config: `1. Settings → Models → Add Model\n2. OpenAI API Key: ${integrationApiToken}\n3. Override OpenAI Base URL: ${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}\n4. Add custom model: ${loadedModelName ?? "current-model"}` },          ].map((item) => (
            <div key={item.name} className="integration-card">
              <div className="integration-card-header">
                <strong>{item.name}</strong>
                <button className="secondary-button" type="button" onClick={() => onCopyText(item.config)}>
                  {t("settingsTab.integrations.copyButton", { defaultValue: "Copy" })}
                </button>
              </div>
              <pre className="integration-snippet">{revealIntegrationKey ? item.config : maskSecretsIn(item.config, [apiToken])}</pre>
            </div>
          ))}
        </div>
      </Panel>
    </div>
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
  // brings its own grid wrapper. That lets Storage use a 2-column layout
  // that stacks Data + Delivery on the left and gives Model Directories
  // the full right column to breathe, while Providers and Integrations
  // keep the standard 2-col ``content-grid``.
  return (
    <div className="settings-layout">
      <div
        className="subtab-bar settings-subtab-bar"
        role="tablist"
        aria-label={t("settingsTab.sectionsAria", { defaultValue: "Settings sections" })}
      >
        {SETTINGS_SECTIONS.map((section) => {
          const isActive = section.id === activeSection;
          return (
            <button
              key={section.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={isActive ? "subtab active" : "subtab"}
              onClick={() => setActiveSection(section.id)}
            >
              {t(section.labelKey, { defaultValue: section.labelDefault })}
            </button>
          );
        })}
      </div>
      <div className="settings-content">{sectionContent}</div>
    </div>
  );
}
