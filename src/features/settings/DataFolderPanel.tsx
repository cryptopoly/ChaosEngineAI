import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { changeDataFolder, checkDataFolder, type DataFolderChange, type DataFolderCheck, type StorageNotices } from "../../api/admin";
import { Panel } from "../../components/Panel";
import { DataNoticeText } from "./dataNotices";
import { errorText } from "../../utils/errorText";
import { SaveNote, useSaveNotes } from "./saveNote";

export interface DataFolderPanelProps {
  /** The folder in use, as the settings give it, until the backend has answered. */
  fallbackPath: string;
  storage: StorageNotices | null;
  onRefresh: () => Promise<void>;
  onPickFolder: () => Promise<string | null>;
  onRestartServer: () => void;
  busyAction: string | null;
}

type Keep = "current" | "existing";
type Pending = { path: string; check: DataFolderCheck | null; error: string | null };

/**
 * Settings > Storage: where chats, settings, documents and film projects are kept. A folder picked is looked at
 * first, so the user reads what will happen, and chooses which data to use when the folder holds some already
 * (BC-13). It is saved with "Save and restart".
 */
export function DataFolderPanel({ fallbackPath, storage, onRefresh, onPickFolder, onRestartServer, busyAction }: DataFolderPanelProps) {
  const { t } = useTranslation("common");
  const { notes, run, clear } = useSaveNotes();
  const [pending, setPending] = useState<Pending | null>(null);
  const [keep, setKeep] = useState<Keep | null>(null);
  const [migration, setMigration] = useState<DataFolderChange["migrationSummary"]>(null);
  const lastLook = useRef(0);

  const current = storage?.dataFolder.path ?? fallbackPath;
  const next = storage?.dataFolder.nextPath ?? null;
  const saving = notes.dataDirectory?.status === "saving";
  const existing = pending?.check?.existing ?? null;
  const ready = Boolean(pending?.check) && !pending?.check?.inUse && (!existing || (existing.isAppData && keep !== null));

  const look = async (path: string) => {
    const mine = ++lastLook.current;
    clear("dataDirectory");
    setKeep(null);
    setPending({ path, check: null, error: null });
    try {
      const check = await checkDataFolder(path);
      if (mine === lastLook.current) setPending({ path, check, error: null });
    } catch (err) {
      if (mine === lastLook.current) setPending({ path, check: null, error: errorText(err) });
    }
  };

  const drop = () => {
    lastLook.current += 1;
    setPending(null);
  };

  const save = (path: string, which: Keep | null) =>
    void run("dataDirectory", async () => {
      const answer = await changeDataFolder(path, which);
      drop();
      setMigration(answer.migrationSummary);
      await onRefresh();
      if (answer.restartRequired) onRestartServer();
    });

  return (
    <Panel
      title={t("settingsTab.dataDirectory.title", { defaultValue: "Data directory" })}
      subtitle={t("settingsTab.dataDirectory.subtitle", {
        defaultValue:
          "Where ChaosEngineAI stores chats, settings, benchmark runs, documents, workspaces, prompts and film projects. Change to a cloud-synced folder (Dropbox, iCloud) to back up or share across machines. API keys and the agent access token stay in your user profile.",
      })}
    >
      <div className="control-stack">
        {/* A missing model folder is told in Model storage, beside the folder. */}
        {storage?.notices.filter((notice) => notice.kind !== "missingModelFolder").map((notice) => (
          <div className={notice.kind === "manyChats" ? "callout quiet" : "callout warning"} key={notice.id} data-testid={`data-notice-${notice.kind}`}>
            <DataNoticeText notice={notice} />
            {/* Else it is said at every start, also when the folder is gone for good. */}
            {notice.kind === "missingFolder" && !next ? (
              <div className="button-row">
                <button className="secondary-button" type="button" disabled={saving || Boolean(busyAction)} onClick={() => save(current, null)}>
                  {t("settingsTab.dataDirectory.stay", { defaultValue: "Stay in the current folder" })}
                </button>
              </div>
            ) : null}
          </div>
        ))}
        <div className="directory-add-row">
          <input
            className="text-input directory-add-path mono-text"
            type="text"
            readOnly
            aria-label={t("settingsTab.dataDirectory.title", { defaultValue: "Data directory" })}
            value={pending ? (pending.check?.path ?? (pending.path || "~/.chaosengine")) : current}
          />
          {(pending ? !pending.path : storage?.dataFolder.isDefault) ? (
            <span className="badge muted">{t("settingsTab.badges.default", { defaultValue: "default" })}</span>
          ) : null}
          <button
            className="secondary-button"
            type="button"
            disabled={saving}
            onClick={async () => {
              const picked = await onPickFolder();
              if (picked) await look(picked);
            }}
          >
            {t("settingsTab.dataDirectory.browseButton", { defaultValue: "Browse..." })}
          </button>
          <button
            className="secondary-button"
            type="button"
            disabled={saving || (pending ? !pending.path : storage?.dataFolder.isDefault && !next)}
            onClick={() => void look("")}
          >
            {t("settingsTab.dataDirectory.resetButton", { defaultValue: "Reset to default" })}
          </button>
        </div>

        {pending ? (
          <div className="callout" data-testid="data-directory-pending">
            {pending.error ? <p className="error-text" role="alert">{pending.error}</p> : null}
            {!pending.check && !pending.error ? (
              <p>{t("settingsTab.dataDirectory.looking", { defaultValue: "Looking at the folder..." })}</p>
            ) : null}
            {pending.check?.inUse ? (
              <p>{t("settingsTab.dataDirectory.inUse", { defaultValue: "This is the folder in use now." })}</p>
            ) : null}
            {existing && !existing.isAppData ? (
              <p className="error-text" role="alert">
                {t("settingsTab.dataDirectory.otherProgram", {
                  items: existing.items.join(", "),
                  defaultValue: "This folder holds files of another program under names the app uses ({items}). Choose an empty folder, or make a new one inside it.",
                })}
              </p>
            ) : null}
            {existing?.isAppData ? (
              <fieldset className="data-folder-choice">
                <legend>
                  {t("settingsTab.dataDirectory.found", {
                    count: existing.chats,
                    defaultValue: "This folder already holds app data ({count, plural, =0 {no chats} one {# chat} other {# chats}}). Which chats and settings should the app use? They are not mixed. Film projects and HTML challenges of both folders are shown together. Nothing is deleted.",
                  })}
                </legend>
                <label className="check-row">
                  <input type="radio" name="data-folder-keep" checked={keep === "current"} onChange={() => setKeep("current")} />
                  <span>{t("settingsTab.dataDirectory.keepCurrent", { defaultValue: "The data I see now. What it replaces in that folder is moved into a \"replaced\" folder there." })}</span>
                </label>
                <label className="check-row">
                  <input type="radio" name="data-folder-keep" checked={keep === "existing"} onChange={() => setKeep("existing")} />
                  <span>{t("settingsTab.dataDirectory.keepExisting", { path: current, defaultValue: "The data in that folder. What I see now stays in {path}; only what that folder does not have is copied to it." })}</span>
                </label>
              </fieldset>
            ) : null}
            {pending.check && !pending.check.inUse && (!existing || keep === "current") ? (
              <p>
                {t("settingsTab.dataDirectory.whatHappens", {
                  path: current,
                  defaultValue: "Your data is copied there now, and the app opens it after the restart. Chats and changes you make before the restart are brought over too. The old copies stay in {path}.",
                })}
              </p>
            ) : null}
            {pending.check && !existing && pending.check.filmProjects > 0 ? (
              <p>
                {t("settingsTab.dataDirectory.foundFilms", {
                  count: pending.check.filmProjects,
                  defaultValue: "{count, plural, one {That folder already holds # film project. It will be shown together with yours.} other {That folder already holds # film projects. They will be shown together with yours.}}",
                })}
              </p>
            ) : null}
            {keep === "existing" ? (
              <p>{t("settingsTab.dataDirectory.whatHappensExisting", { path: current, defaultValue: "The app opens that data after the restart. Chats you write before the restart stay in {path}." })}</p>
            ) : null}
            <div className="button-row">
              <button
                className="primary-button"
                type="button"
                disabled={!ready || saving || Boolean(busyAction)}
                onClick={() => save(pending.path, existing ? keep : null)}
              >
                {t("settingsTab.saveAndRestart", { defaultValue: "Save and restart" })}
              </button>
              <button className="secondary-button" type="button" disabled={saving} onClick={drop}>
                {t("actions.cancel", { defaultValue: "Cancel" })}
              </button>
            </div>
          </div>
        ) : null}
        <SaveNote state={notes.dataDirectory} testId="data-directory-note" />

        {next && !pending ? (
          <div className="callout" data-testid="data-directory-next">
            <p>
              {storage?.dataFolder.nextBringsChats
                ? t("settingsTab.dataDirectory.next", { defaultValue: "From the next start the app uses this folder. Chats and changes you make until then are brought over:" })
                : t("settingsTab.dataDirectory.nextExisting", { path: current, defaultValue: "From the next start the app uses the data in this folder. Chats you write until then stay in {path}:" })}
            </p>
            <p className="mono-text">{next}</p>
            <div className="button-row">
              <button className="primary-button" type="button" disabled={saving || Boolean(busyAction)} onClick={onRestartServer}>
                {t("modelStoragePanel.restartBackendNow", { defaultValue: "Restart backend now" })}
              </button>
              <button className="secondary-button" type="button" disabled={saving || Boolean(busyAction)} onClick={() => save(current, null)}>
                {t("settingsTab.dataDirectory.stay", { defaultValue: "Stay in the current folder" })}
              </button>
            </div>
          </div>
        ) : null}
        {migration?.replaced ? (
          <div className="help-text" data-testid="data-directory-replaced">
            <p>{t("dataDirRestart.replaced", { defaultValue: "The data that was in the new folder is kept here:" })}</p>
            <p className="mono-text">{migration.replaced}</p>
          </div>
        ) : null}
        {migration?.leftBehind?.length ? (
          <div className="help-text" data-testid="data-directory-left-behind">
            <p>
              {t("dataDirRestart.leftBehind", {
                defaultValue: "Not copied: generated images and videos, film exports and render caches, agent uploads and model files stay in the old folder. Copy these folders yourself if you want them in the new place:",
              })}
            </p>
            {migration.leftBehind.map((path) => <p className="mono-text" key={path}>{path}</p>)}
          </div>
        ) : null}
        <p className="help-text">
          {t("settingsTab.dataDirectory.helpText", {
            defaultValue:
              "Changes take effect after the backend restarts. Chats, settings, documents, workspaces, prompts and film projects (with their clips) are copied to the new place; the old files are left in place. Generated images and videos, film exports and model files are not copied: they stay in the old folder, which is listed here after the restart.",
          })}
        </p>
      </div>
    </Panel>
  );
}
