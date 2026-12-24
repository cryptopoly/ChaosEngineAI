/**
 * Updates (Settings > General > About): a manual "Check for updates" next to the silent check the app runs at
 * start-up. What it finds shows above the page (app/UpdateNotice.tsx); a version that was downloaded and left for later
 * is installed from here. Shown only in the desktop app, where the updater exists.
 */
import { useState, useSyncExternalStore } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { useTranslation } from "react-i18next";
import { checkForUpdates, installUpdate, updateState } from "../../updater";

export function UpdatesRow({ desktop = isTauri() }: { desktop?: boolean }) {
  const { t } = useTranslation("common");
  const [checking, setChecking] = useState(false);
  const update = useSyncExternalStore(updateState.subscribe, updateState.get, updateState.get);
  if (!desktop) return null;
  const underWay = update?.step === "downloading" || update?.step === "installing" || update?.step === "installed";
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
        {update?.step === "ready" ? (
          <button type="button" className="primary-button" onClick={() => void installUpdate()}>
            {t("updateNotice.restartAndInstall", { defaultValue: "Restart and install version {version}", version: update.version })}
          </button>
        ) : (
          <button type="button" className="secondary-button" disabled={checking || underWay} onClick={() => void check()}>
            {checking
              ? t("settingsTab.updates.checking", { defaultValue: "Checking…" })
              : t("settingsTab.updates.check", { defaultValue: "Check for updates" })}
          </button>
        )}
      </div>
    </div>
  );
}
