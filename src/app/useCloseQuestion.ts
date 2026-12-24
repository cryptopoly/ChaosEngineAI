import { useEffect } from "react";
import { isTauri } from "@tauri-apps/api/core";
import i18next from "i18next";
import { confirmClose } from "../features/server/restartConfirm";
import { updateState } from "../updater";

/** Answers the shell when the person closes the window or quits (closing.rs): asks first while work is running (D0319). */
export function useCloseQuestion(): void {
  useEffect(() => {
    if (!isTauri()) return undefined;
    const listening = import("@tauri-apps/api/event").then(({ listen }) => listen("close-asked", () => void answerClose()));
    listening.catch(() => undefined);
    return () => void listening.then((stop) => stop(), () => undefined);
  }, []);
}

export async function answerClose(): Promise<void> {
  const [{ invoke }, { exit }] = await Promise.all([import("@tauri-apps/api/core"), import("@tauri-apps/plugin-process")]);
  const update = updateState.get();
  const installing = update?.step === "installing"
    ? [i18next.t("common:updateNotice.installing", { defaultValue: "Installing version {version}. The app restarts by itself.", version: update.version })]
    : [];
  if (await confirmClose(() => void invoke("hold_close"), installing)) await exit(0);
  else await invoke("stay_open");
}
