/** Where upscaled videos are saved, with a folder picker (desktop app only), in a closed Output group. */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchVideoUpscaleFolder, setVideoUpscaleFolder, type VideoUpscaleFolder } from "../../api/videoUpscale";
import { Disclosure } from "../../components/Disclosure";
import { middleTruncate } from "../../utils/middleTruncate";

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
  const shortPath = middleTruncate(folder.folder);
  return (
    <Disclosure
      id="upscale-output"
      title={t("videoUpscale.folder.group", { defaultValue: "Output" })}
      summary={folder.custom ? shortPath : t("videoUpscale.folder.defaultSummary", { defaultValue: "Video folder" })}
    >
    <div className="video-upscale-folder">
      <span className="muted-text" title={folder.folder}>{t("videoUpscale.folder.label", { defaultValue: "Save to {path}", path: shortPath })}</span>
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
    </Disclosure>
  );
}
