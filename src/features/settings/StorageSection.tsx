import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { confirmRestart } from "../server/restartConfirm";
import { DataFolderPanel } from "./DataFolderPanel";
import { folderExample } from "./folderExample";
import { ModelStoragePanel } from "./ModelStoragePanel";
import { useStorageNotices } from "./dataNotices";
import { RemoveAppLink } from "./HelpLinks";
import { SaveNote, useSaveNotes } from "./saveNote";
import type { SaveSettingsPatch } from "./settingsPatch";
import type { SettingsDraft } from "../../types/chat";

export interface StorageSectionProps {
  settingsDraft: SettingsDraft;
  newDirectoryLabel: string;
  onNewDirectoryLabelChange: (label: string) => void;
  newDirectoryPath: string;
  onNewDirectoryPathChange: (path: string) => void;
  onPickFolder: () => Promise<string | null>;
  onSaveSettingsPatch: SaveSettingsPatch;
  onPickDirectory: (currentPath?: string) => Promise<string | null>;
  onAddDirectory: () => Promise<unknown> | undefined;
  onUpdateDirectoryPath: (directoryId: string, nextPath: string) => Promise<unknown>;
  onToggleDirectory: (directoryId: string) => Promise<unknown>;
  onRemoveDirectory: (directoryId: string) => Promise<unknown>;
  backendOnline: boolean;
  onRestartServer: () => void;
  busyAction: string | null;
  platform?: string;
  onOpenExternalUrl: (url: string) => void;
}

/** A folder of the app's own list ("~/...") appears with the first model that needs it; one somebody chose is missed. */
function FolderBadge({ directory }: { directory: SettingsDraft["modelDirectories"][number] }) {
  const { t } = useTranslation("common");
  if (directory.exists) {
    return <span className="badge success">{t("settingsTab.modelDirectories.foundBadge", { defaultValue: "Found" })}</span>;
  }
  if (directory.source === "default" && directory.path.startsWith("~/") && !directory.realPath) {
    return <span className="badge muted">{t("settingsTab.defaultFolders.notThereYet", { defaultValue: "Not there yet" })}</span>;
  }
  return <span className="badge warning">{t("settingsTab.modelDirectories.missingBadge", { defaultValue: "Missing" })}</span>;
}

/**
 * Settings > Storage: data directory, delivery folders, model storage and model directories (moved out of SettingsTab).
 * Every change saves at once with a "Saved" note beside it (SHELL-5); the data folder, which needs the backend
 * restarted, waits for "Save and restart".
 */
export function StorageSection({
  settingsDraft,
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
  backendOnline,
  onRestartServer,
  busyAction,
  platform,
  onOpenExternalUrl,
}: StorageSectionProps) {
  const { t } = useTranslation("common");
  const { notes, run, clear } = useSaveNotes();
  // Every restart from this section asks first when work is running (SC-11). A path saved before a "no" stays saved:
  // both panels then say it waits for the restart and offer it again.
  const restart = () => void confirmRestart().then((yes) => { if (yes) onRestartServer(); });
  // Read again after a restart: it can bring another data folder, or something to say about the files in it.
  const { state: storage, refresh: refreshStorage } = useStorageNotices(backendOnline && !busyAction);

  const pickDeliveryFolder = async (field: "imageOutputsDirectory" | "videoOutputsDirectory") => {
    const picked = await onPickFolder();
    if (picked) void run(field, () => onSaveSettingsPatch({ [field]: picked }, { revert: true }));
  };

  // Resolve the effective paths for the delivery folders so we can show the
  // real value in each input rather than a placeholder-flavoured hint. The
  // frontend doesn't expand ``~`` — we leave that for the backend — so the
  // user sees the same shape the backend prints in logs. When the user
  // hasn't set an override we mark the row with a small "default" tag so
  // it's unambiguous whether the path is inherited or explicit.
  const effectiveDataDirectory = storage?.dataFolder.path || settingsDraft.dataDirectory || "~/.chaosengine";
  const imagesOutputsOverride = (settingsDraft.imageOutputsDirectory ?? "").trim();
  const videosOutputsOverride = (settingsDraft.videoOutputsDirectory ?? "").trim();
  const effectiveImagesOutputs = imagesOutputsOverride || `${effectiveDataDirectory}/images/outputs`;
  const effectiveVideosOutputs = videosOutputsOverride || `${effectiveDataDirectory}/videos/outputs`;

  // Show a "default" badge beside the path when the user hasn't set an override, so it's unambiguous whether the
  // row is inherited from the data directory or explicit.
  const imagesOutputsIsDefault = !imagesOutputsOverride;
  const videosOutputsIsDefault = !videosOutputsOverride;

  return (
    <div className="settings-storage-grid">
      <div className="settings-storage-col">
        <DataFolderPanel
          fallbackPath={effectiveDataDirectory}
          storage={storage}
          onRefresh={refreshStorage}
          onPickFolder={onPickFolder}
          onRestartServer={restart}
          busyAction={busyAction}
        />
        <Panel
          title={t("settingsTab.deliveryFolders.title", { defaultValue: "Delivery folders" })}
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
              <button className="secondary-button" type="button" onClick={() => void pickDeliveryFolder("imageOutputsDirectory")}>
                {t("settingsTab.deliveryFolders.browseButton", { defaultValue: "Browse..." })}
              </button>
              <button
                className="secondary-button"
                type="button"
                disabled={imagesOutputsIsDefault}
                onClick={() => void run("imageOutputsDirectory", () => onSaveSettingsPatch({ imageOutputsDirectory: "" }, { revert: true }))}
              >
                {t("settingsTab.deliveryFolders.resetButton", { defaultValue: "Reset to default" })}
              </button>
            </div>
            <SaveNote state={notes.imageOutputsDirectory} testId="images-folder-note" />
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
              <button className="secondary-button" type="button" onClick={() => void pickDeliveryFolder("videoOutputsDirectory")}>
                {t("settingsTab.deliveryFolders.browseButton", { defaultValue: "Browse..." })}
              </button>
              <button
                className="secondary-button"
                type="button"
                disabled={videosOutputsIsDefault}
                onClick={() => void run("videoOutputsDirectory", () => onSaveSettingsPatch({ videoOutputsDirectory: "" }, { revert: true }))}
              >
                {t("settingsTab.deliveryFolders.resetButton", { defaultValue: "Reset to default" })}
              </button>
            </div>
            <SaveNote state={notes.videoOutputsDirectory} testId="videos-folder-note" />
            <p className="help-text">
              {t("settingsTab.deliveryFolders.helpText", {
                defaultValue:
                  "New artifacts go to the folder you pick right away — no backend restart needed. Existing renders stay where they were written. Reset returns the row to the default under the Data Directory.",
              })}{" "}
              {t("studio:picturePages.galleryFolder", { defaultValue: "The Gallery shows the folder set here, not earlier ones." })}
            </p>
          </div>
        </Panel>
        <ModelStoragePanel
          backendOnline={backendOnline}
          onRestartServer={restart}
          busyAction={busyAction}
          onPickDirectory={onPickDirectory}
          platform={platform}
          missing={storage?.notices.find((notice) => notice.kind === "missingModelFolder")}
        />
      </div>
      <Panel
        title={t("settingsTab.modelDirectories.title", { defaultValue: "Model directories" })}
        subtitle={t("settingsTab.modelDirectories.subtitle", {
          defaultValue:
            "Add the folders ChaosEngineAI should scan for local models, including custom paths and shared model directories.",
        })}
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
              placeholder={folderExample(platform, "AI_Models")}
              aria-label={t("settingsTab.modelDirectories.pathLabel", { defaultValue: "Folder path" })}
              value={newDirectoryPath}
              onChange={(event) => {
                onNewDirectoryPathChange(event.target.value);
                clear("modelDirectories");
              }}
            />
            <button
              className="secondary-button"
              type="button"
              onClick={async () => {
                const picked = await onPickDirectory(newDirectoryPath);
                if (picked) {
                  clear("modelDirectories");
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
            <button
              className="secondary-button"
              type="button"
              disabled={notes.modelDirectories?.status === "saving"}
              onClick={() => {
                const saving = onAddDirectory();
                if (saving) void run("modelDirectories", () => saving);
              }}
            >
              {t("settingsTab.modelDirectories.addButton", { defaultValue: "Add" })}
            </button>
          </div>
          <SaveNote state={notes.modelDirectories} testId="model-directories-note" />
          <div className="list scrollable-list directory-list">
            {settingsDraft.modelDirectories.map((directory) => (
              <div className="list-row directory-row" key={directory.id}>
                <div className="directory-row-info">
                  <strong>{directory.label}</strong>
                  <p className="mono-text">{directory.realPath ?? directory.path}</p>
                </div>
                <div className="directory-row-actions">
                  <FolderBadge directory={directory} />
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
                      const picked = await onPickDirectory(directory.realPath ?? directory.path);
                      if (picked) void run(`dir:${directory.id}`, () => onUpdateDirectoryPath(directory.id, picked));
                    }}
                  >
                    {t("settingsTab.modelDirectories.changeButton", { defaultValue: "Change…" })}
                  </button>
                  <button className="secondary-button small-button" type="button" onClick={() => void run(`dir:${directory.id}`, () => onToggleDirectory(directory.id))}>
                    {directory.enabled
                      ? t("settingsTab.modelDirectories.disableButton", { defaultValue: "Disable" })
                      : t("settingsTab.modelDirectories.enableButton", { defaultValue: "Enable" })}
                  </button>
                  {directory.source === "user" ? (
                    <button className="secondary-button small-button" type="button" onClick={() => void run("modelDirectories", () => onRemoveDirectory(directory.id))}>
                      {t("settingsTab.modelDirectories.removeButton", { defaultValue: "Remove" })}
                    </button>
                  ) : null}
                </div>
                <SaveNote state={notes[`dir:${directory.id}`]} />
              </div>
            ))}
          </div>
          <RemoveAppLink onOpen={onOpenExternalUrl} />
        </div>
      </Panel>
    </div>
  );
}
