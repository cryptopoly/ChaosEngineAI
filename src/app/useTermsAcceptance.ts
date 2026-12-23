/** The first-run terms of use: saving the acceptance, or closing the app. */
import { useState, type Dispatch, type SetStateAction } from "react";
import { updateSettings } from "../api";
import { TERMS_VERSION } from "../features/terms/termsLogic";
import type { WorkspaceData } from "../types";
import { errorText } from "../utils/errorText";

export function useTermsAcceptance(setWorkspace: Dispatch<SetStateAction<WorkspaceData>>) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function accept() {
    setBusy(true);
    setError(null);
    try {
      const { settings } = await updateSettings({ termsAcceptedVersion: TERMS_VERSION });
      setWorkspace((current) => ({
        ...current,
        settings: {
          ...current.settings,
          termsAcceptedVersion: settings.termsAcceptedVersion,
          termsAcceptedAt: settings.termsAcceptedAt,
        },
      }));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  async function quit() {
    // Desktop build only; the web / dev build keeps the screen.
    try {
      const { exit } = await import("@tauri-apps/plugin-process");
      await exit(0);
    } catch {
      // Not running inside the desktop shell.
    }
  }

  return { busy, error, onAgree: () => void accept(), onQuit: () => void quit() };
}
