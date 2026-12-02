import { check } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { ask, message } from "@tauri-apps/plugin-dialog";
import i18next from "i18next";

// Run an update check against the GitHub Releases endpoint configured in
// tauri.conf.json. We prompt the user before downloading and again before
// relaunching, since the app holds local model state in memory.
export async function checkForUpdates(opts: { silent?: boolean } = {}): Promise<void> {
  try {
    const update = await check();
    if (!update?.available) {
      if (!opts.silent) {
        await message(
          i18next.t("common:updater.noUpdatesMessage", {
            defaultValue: "You're on the latest version of ChaosEngineAI.",
          }),
          {
            title: i18next.t("common:updater.noUpdatesTitle", { defaultValue: "No updates" }),
            kind: "info",
          },
        );
      }
      return;
    }

    const proceed = await ask(
      i18next.t("common:updater.availableMessage", {
        defaultValue: "Version {version} is available (you're on {current}).\n\nDownload and install now?",
        version: update.version,
        current: update.currentVersion,
      }),
      {
        title: i18next.t("common:updater.availableTitle", { defaultValue: "ChaosEngineAI update available" }),
        kind: "info",
      },
    );
    if (!proceed) return;

    await update.downloadAndInstall();
    await relaunch();
  } catch (error) {
    if (!opts.silent) {
      await message(
        i18next.t("common:updater.failedMessage", {
          defaultValue: "Update check failed: {error}",
          error: String(error),
        }),
        {
          title: i18next.t("common:updater.failedTitle", { defaultValue: "Update error" }),
          kind: "error",
        },
      );
    } else {
      // eslint-disable-next-line no-console
      console.warn("[updater] silent check failed", error);
    }
  }
}
