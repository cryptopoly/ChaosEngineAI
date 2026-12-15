/**
 * The two optional "where does it go" fields of the Music Studio and the Sounds mode: a title (names the
 * file and its tags) and the folder a copy is also saved into. The folder is remembered by the backend
 * (`outputDirectory` in the music settings); an empty one means the Music Library only.
 */
import { useTranslation } from "react-i18next";

export const TITLE_MAX = 200;

export interface MusicSaveFieldsProps {
  title: string;
  onTitle: (title: string) => void;
  /** The remembered folder, "" or undefined for the Library only. */
  folder: string | undefined;
  onFolder: (path: string) => void;
  /** The system folder picker; absent where there is none (the folder row is then hidden). */
  onPickFolder?: (current?: string) => Promise<string | null>;
  disabled?: boolean;
}

export function MusicSaveFields({ title, onTitle, folder, onFolder, onPickFolder, disabled }: MusicSaveFieldsProps) {
  const { t } = useTranslation("studio");
  const chosen = (folder ?? "").trim();
  async function choose() {
    const picked = await onPickFolder?.(chosen || undefined);
    if (picked) onFolder(picked);
  }
  return (
    <>
      <label className="music-studio__field">
        <span className="music-studio__label">{t("musicStudio.save.titleLabel", { defaultValue: "Title (optional)" })}</span>
        <input
          className="text-input"
          type="text"
          maxLength={TITLE_MAX}
          value={title}
          disabled={disabled}
          onChange={(event) => onTitle(event.target.value)}
          placeholder={t("musicStudio.save.titlePlaceholder", { defaultValue: "Names the file and its tags" })}
        />
      </label>
      {onPickFolder ? (
        <div className="music-studio__field music-save-folder">
          <span className="music-studio__label">{t("musicStudio.save.folderLabel", { defaultValue: "Save to" })}</span>
          <div className="directory-add-row">
            <input
              className="text-input directory-add-path mono-text"
              type="text"
              readOnly
              aria-label={t("musicStudio.save.folderLabel", { defaultValue: "Save to" })}
              value={chosen || t("musicStudio.save.libraryDefault", { defaultValue: "Music Library only (default)" })}
            />
            <button type="button" className="secondary-button" disabled={disabled} onClick={() => void choose()}>
              {t("musicStudio.save.choose", { defaultValue: "Choose folder…" })}
            </button>
            <button type="button" className="secondary-button" disabled={disabled || !chosen} onClick={() => onFolder("")}>
              {t("musicStudio.save.useDefault", { defaultValue: "Use the default" })}
            </button>
          </div>
          {chosen ? <small className="muted-text">{t("musicStudio.save.note", { defaultValue: "A copy named after the title is saved in this folder too." })}</small> : null}
        </div>
      ) : null}
    </>
  );
}
