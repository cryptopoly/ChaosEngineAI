/**
 * Updates (Settings > General > About): a manual "Check for updates" next to the silent check the app runs at
 * start-up. It uses the same `checkForUpdates` (Tauri updater), which says when the app is up to date, offers a
 * newer version, or reports a failed check. Shown only in the desktop app, where the updater exists.
 */
import { useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { useTranslation } from "react-i18next";
import { checkForUpdates } from "../../updater";

export function UpdatesRow({ desktop = isTauri() }: { desktop?: boolean }) {
  const { t } = useTranslation("common");
  const [checking, setChecking] = useState(false);
  if (!desktop) return null;
  const check = async () => {
    setChecking(true);
    try {
      await checkForUpdates();
    } finally {
      setChecking(false);
    }
  };
  return (
    <div className="settings-about-row">
      <h3>{t("settingsTab.updates.title", { defaultValue: "Updates" })}</h3>
      <p className="help-text">
        {t("settingsTab.updates.subtitle", {
          defaultValue: "ChaosEngineAI checks for a new version when it starts. You can also check now.",
        })}
      </p>
      <div className="button-row">
        <button type="button" className="secondary-button" disabled={checking} onClick={() => void check()}>
          {checking
            ? t("settingsTab.updates.checking", { defaultValue: "Checking…" })
            : t("settingsTab.updates.check", { defaultValue: "Check for updates" })}
        </button>
      </div>
    </div>
  );
}
