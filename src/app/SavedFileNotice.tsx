import { useEffect, useSyncExternalStore } from "react";
import { useTranslation } from "react-i18next";
import { isTauri } from "@tauri-apps/api/core";
import { hearSaved, savedFile } from "../utils/saveFile";

const SHOWN_MS = 15_000;

/** Says which file was saved and where, or that it was not. A failure stands until it is dismissed. */
export function SavedFileNotice() {
  const { t: tCommon } = useTranslation("common");
  const file = useSyncExternalStore(savedFile.subscribe, savedFile.get, savedFile.get);

  useEffect(() => {
    if (!isTauri()) return undefined;
    const listening = import("@tauri-apps/api/event").then(({ listen }) =>
      listen<Parameters<typeof hearSaved>[0]>("file-saved", (event) => hearSaved(event.payload)),
    );
    listening.catch(() => undefined);
    return () => void listening.then((stop) => stop(), () => undefined);
  }, []);

  useEffect(() => {
    if (!file || file.state === "failed") return undefined;
    const timer = setTimeout(savedFile.dismiss, SHOWN_MS);
    return () => clearTimeout(timer);
  }, [file]);

  if (!file) return null;
  const { name, path } = file;
  const failed = file.state === "failed";
  return (
    <div className={`notice-banner saved-file-notice${failed ? " error-banner" : ""}`} role={failed ? "alert" : "status"}>
      <span>
        {{
          started: tCommon("savedFile.started", { defaultValue: "Your browser is saving {name}.", name }),
          saved: tCommon("savedFile.saved", { defaultValue: "{name} is saved.", name }),
          failed: tCommon("savedFile.failed", {
            defaultValue: "{name} could not be saved. Check that your Downloads folder has space and can be written to, then try again.",
            name,
          }),
        }[file.state]}
        {path ? <span className="mono-text">{path}</span> : null}
      </span>
      <button className="secondary-button" type="button" onClick={savedFile.dismiss}>
        {tCommon("actions.dismiss", { defaultValue: "Dismiss" })}
      </button>
    </div>
  );
}
