import type { SetStateAction } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { ModelStoragePanel } from "./ModelStoragePanel";
import type { SettingsDraft } from "../../types/chat";

export interface StorageSectionProps {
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
  backendOnline: boolean;
  onRestartServer: () => void;
  busyAction: string | null;
}

/** Settings > Storage: data directory, delivery folders, model storage and model directories (moved out of SettingsTab). */
export function StorageSection({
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
  backendOnline,
  onRestartServer,
  busyAction,
}: StorageSectionProps) {
  const { t } = useTranslation("common");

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

  // Show a "default" badge beside the path when the user hasn't set an
  // override so it's unambiguous whether the row is inherited from the data
  // directory or explicit. The data directory itself also gets a default
  // marker when it's empty (the fallback path is shown in the input).
  const dataDirectoryIsDefault = !settingsDraft.dataDirectory?.trim();
  const imagesOutputsIsDefault = !imagesOutputsOverride;
  const videosOutputsIsDefault = !videosOutputsOverride;

  return (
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
                aria-label={t("settingsTab.dataDirectory.title", { defaultValue: "Data Directory" })}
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
                aria-label={t("settingsTab.deliveryFolders.imagesFolderLabel", { defaultValue: "Images folder" })}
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
                aria-label={t("settingsTab.deliveryFolders.videosFolderLabel", { defaultValue: "Videos folder" })}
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
              aria-label={t("settingsTab.modelDirectories.labelPlaceholder", {
                defaultValue: "Label (e.g. Shared models)",
              })}
              value={newDirectoryLabel}
              onChange={(event) => onNewDirectoryLabelChange(event.target.value)}
            />
            <input
              className="text-input directory-add-path"
              type="text"
              placeholder="~/AI_Models"
              aria-label={t("settingsTab.modelDirectories.pathLabel", { defaultValue: "Folder path" })}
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
}
