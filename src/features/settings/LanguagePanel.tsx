/**
 * FU-042 — Language + clock-format settings panel.
 *
 * Renders a dropdown of supported locales (each shown in its own
 * endonym per i18n convention), a 12h / 24h / system clock override,
 * and a "Help improve translations" link that opens the relevant
 * locale's JSON tree on GitHub.
 *
 * On dropdown change we *both* (a) call ``changeLocale`` so i18next
 * re-renders the live UI immediately, and (b) save the choice at once
 * (SHELL-5), with a "Saved" note beside it.  Without (a) the user would
 * have to restart before seeing the new locale; without (b) the choice
 * would vanish on reload.
 */

import { useTranslation } from "react-i18next";
import { invoke } from "@tauri-apps/api/core";
import { Panel } from "../../components/Panel";
import { CopyButton } from "../../components/CopyButton";
import { Disclosure } from "../../components/Disclosure";
import { changeLocale, detectLocale, EXPERIMENTAL_LOCALES, SUPPORTED_LOCALES, type SupportedLocale } from "../../i18n";
import enMeta from "../../locales/en/meta.json";
import type { SettingsDraft } from "../../types/chat";
import type { SetStateAction } from "react";
import { SaveNote, useSaveNotes } from "./saveNote";
import type { SaveSettingsPatch } from "./settingsPatch";

/**
 * Push the picked locale into the Tauri shell so native menu / tray /
 * updater dialog strings flip too.  Fails silently in browser dev mode
 * (vite serve without Tauri) — the React UI re-renders regardless and
 * the user just doesn't see native chrome update.
 */
async function syncTauriLocale(locale: string): Promise<void> {
  try {
    await invoke("set_app_locale", { locale });
  } catch {
    // Browser dev mode or older Tauri build without the command — fine.
  }
}

interface LocaleEntry {
  code: string;
  endonym: string;
  rtl: boolean;
}

const REPO_TRANSLATIONS_BASE =
  "https://github.com/cryptopoly/ChaosEngineAI/tree/main/src/locales";

export interface LanguagePanelProps {
  settingsDraft: SettingsDraft;
  onSettingsDraftChange: (action: SetStateAction<SettingsDraft>) => void;
  onSaveSettingsPatch: SaveSettingsPatch;
}

export function LanguagePanel({
  settingsDraft,
  onSettingsDraftChange,
  onSaveSettingsPatch,
}: LanguagePanelProps) {
  const { t, i18n } = useTranslation("common");
  const { notes, run } = useSaveNotes();

  const locales: LocaleEntry[] = (enMeta as { supportedLocales: LocaleEntry[] }).supportedLocales;
  const selected = settingsDraft.locale || "system";
  const activeLocale = i18n.language;
  // D-69: community locales (Klingon) show a one-line note while
  // picked or active, so nobody mistakes a fan translation for a
  // reviewed one.
  const showCommunityNote =
    EXPERIMENTAL_LOCALES.has(selected as SupportedLocale) ||
    EXPERIMENTAL_LOCALES.has(activeLocale as SupportedLocale);

  // Resolve target GitHub URL for the *currently-active* locale (not the
  // pending dropdown value) — the user sees something to fix in the live
  // language, then jumps to that locale's tree to edit + open a PR.
  const githubUrl = `${REPO_TRANSLATIONS_BASE}/${activeLocale || "en"}`;
  // The link names the language ("Deutsch"), not its code ("de").
  const activeName = locales.find((entry) => entry.code === activeLocale)?.endonym ?? (activeLocale || "English");

  const handleLocaleChange = (next: string) => {
    onSettingsDraftChange((current) => ({ ...current, locale: next }));
    // Persist immediately (the FirstLaunchLocaleBanner contract): a locale pick survives a cold restart.
    // A refused save shows its reason beside the dropdown.
    void run("locale", () => onSaveSettingsPatch({ locale: next }));
    // Apply live so the UI flips immediately.
    if (next === "system") {
      // Back to the system language now, the same one a cold start would
      // pick. Doing nothing here left the app in the language chosen
      // before until the next launch, so the option looked broken.
      void changeLocale(detectLocale());
      return;
    }
    if (SUPPORTED_LOCALES.includes(next as SupportedLocale)) {
      void changeLocale(next as SupportedLocale);
      void syncTauriLocale(next);
    }
  };

  const handleClockChange = (next: SettingsDraft["clockFormat"]) => {
    onSettingsDraftChange((current) => ({ ...current, clockFormat: next }));
    void run("clockFormat", () => onSaveSettingsPatch({ clockFormat: next }));
  };

  return (
    <Panel
      title={t("languagePanel.title", { defaultValue: "Language and time" })}
      subtitle={t("languagePanel.subtitle", {
        defaultValue:
          "Choose the language used across the app and how clock times are shown. New choices apply and save at once.",
      })}
    >
      <div className="control-stack">
        <label className="field-row" htmlFor="settings-language-select">
          <span className="field-label">{t("languagePanel.label", { defaultValue: "Language" })}</span>
          <select
            id="settings-language-select"
            className="text-input"
            value={selected}
            onChange={(event) => handleLocaleChange(event.target.value)}
          >
            <option value="system">{t("languagePanel.systemDefault", { defaultValue: "System default" })}</option>
            {locales.map((entry) => (
              <option key={entry.code} value={entry.code}>
                {entry.endonym}
              </option>
            ))}
          </select>
        </label>
        <SaveNote state={notes.locale} testId="locale-note" />
        {showCommunityNote ? (
          <p className="help-text" data-testid="language-community-note">
            {t("languagePanel.communityNote", {
              defaultValue: "Fan translation, machine-assisted, corrections welcome.",
            })}
          </p>
        ) : null}
        <p className="help-text">
          {t("languagePanel.helpText", {
            defaultValue:
              "Each language is shown in its own writing. Missing translations fall back to English.",
          })}
        </p>

        <div className="field">
          <span id="settings-clock-format-label">
            {t("languagePanel.clockFormatAria", { defaultValue: "Clock format" })}
          </span>
          <div
            className="segmented"
            role="radiogroup"
            aria-labelledby="settings-clock-format-label"
          >
            {(["system", "12h", "24h"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={settingsDraft.clockFormat === mode}
                className={settingsDraft.clockFormat === mode ? "segment active" : "segment"}
                onClick={() => handleClockChange(mode)}
              >
                {mode === "system"
                  ? t("languagePanel.clockSystem", { defaultValue: "System" })
                  : mode === "12h"
                    ? t("languagePanel.clock12h", { defaultValue: "12-hour" })
                    : t("languagePanel.clock24h", { defaultValue: "24-hour" })}
              </button>
            ))}
          </div>
          <SaveNote state={notes.clockFormat} testId="clock-note" />
        </div>
        <p className="help-text">
          {t("languagePanel.clockHint", {
            defaultValue:
              "System follows your language's default (12-hour for US English, 24-hour elsewhere). Pick a side if you'd rather override that.",
          })}
        </p>

        <Disclosure id="settings-help-translate" title={t("languagePanel.helpImprove", { defaultValue: "Help improve translations" })}>
          <p className="help-text">
            {t("languagePanel.helpImproveHint", {
              defaultValue: "Spotted something that reads wrong? Open this language's files on GitHub and suggest a fix.",
            })}
          </p>
          <div className="button-row language-github-row">
            <a
              className="link-button"
              href={githubUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              {t("languagePanel.openOnGithub", {
                locale: activeName,
                defaultValue: `Open ${activeName} on GitHub →`,
              })}
            </a>
            <CopyButton text={githubUrl} />
          </div>
        </Disclosure>
      </div>
    </Panel>
  );
}
