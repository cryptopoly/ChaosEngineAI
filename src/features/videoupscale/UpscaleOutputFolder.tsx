/** Where upscaled films are saved, with a folder picker (desktop app only). */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoUpscaleFolder, setVideoUpscaleFolder, type VideoUpscaleFolder } from "../../api/videoUpscale";

export function UpscaleOutputFolder() {
  const { t } = useTranslation("studio");
  const [folder, setFolder] = useState<VideoUpscaleFolder | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchVideoUpscaleFolder().then(setFolder).catch(() => {});
  }, []);

  const save = (path: string) =>
    setVideoUpscaleFolder(path).then((next) => {
      setFolder(next);
      setError(null);
    });
  const change = async () => {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const picked = await invoke<string | null>("pick_directory");
      if (picked) await save(picked);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  if (!folder) return null;
  return (
    <div className="video-upscale-folder">
      <span className="muted-text">{t("videoUpscale.folder.label", { defaultValue: "Save to {path}", path: folder.folder })}</span>
      <div className="button-row">
        <button type="button" className="secondary-button" onClick={() => void change()}>
          {t("videoUpscale.folder.change", { defaultValue: "Change folder…" })}
        </button>
        {folder.custom ? (
          <button type="button" className="secondary-button" onClick={() => void save("")}>
            {t("videoUpscale.folder.reset", { defaultValue: "Use default" })}
          </button>
        ) : null}
      </div>
      {error ? <p className="error-text">{error}</p> : null}
    </div>
  );
}
