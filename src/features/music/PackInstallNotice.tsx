/**
 * The install notice of a pack one kind of music row needs (the sounds pack, ACE Music), under that row on Music and
 * Audio Models: shown only while the pack is missing, installing or failed, and gone once it is installed. Same
 * terminal log panel as the music pack banner. The caller supplies the pack's name and what it is for.
 */
import { useTranslation } from "react-i18next";
import type { MusicInstallJob, MusicSoundRuntime } from "../../types";

export interface PackInstallNoticeProps {
  pack: MusicSoundRuntime | undefined;
  job: MusicInstallJob | null;
  /** The notice's heading and the button's words ("Install the sounds pack"). */
  title: string;
  failedTitle: string;
  body: string;
  onInstall: () => void;
  onCancel: () => void;
}

export function PackInstallNotice({ pack, job, title, failedTitle, body, onInstall, onCancel }: PackInstallNoticeProps) {
  const { t } = useTranslation("studio");
  const running = Boolean(job?.running);
  const failed = Boolean(job?.error) && !running;
  if (!pack || pack.unavailableReason || (pack.installed && !running && !failed)) return null;
  const percent = Math.max(0, Math.min(100, Math.round(job?.percent ?? 0)));

  return (
    <div className={`callout music-pack-banner${failed ? " error" : " quiet"}`}>
      <div className="music-pack-banner__head">
        <div>
          <strong>
            {failed ? failedTitle : title}
          </strong>
          <p className="muted-text">
            {body}
          </p>
        </div>
        <div className="button-row">
          {running ? (
            <button type="button" className="secondary-button" onClick={() => onCancel()}>
              {t("musicModels.pack.cancel", { defaultValue: "Cancel" })}
            </button>
          ) : (
            <button type="button" className="primary-button" onClick={() => onInstall()}>
              {failed ? t("error.retry", { defaultValue: "Retry" }) : title}
            </button>
          )}
        </div>
      </div>
      {running ? (
        <div className="music-pack-banner__progress">
          <progress className="music-pack-banner__bar" max={100} value={percent} />
          <span className="muted-text">
            {job?.phaseLabel || job?.message || t("musicModels.pack.working", { defaultValue: "Working…" })} · {percent}%
          </span>
        </div>
      ) : null}
      {failed ? <p className="muted-text">{t("musicModels.pack.failedBody", { defaultValue: "The details are below. You can try again." })}</p> : null}
      {job && job.log.length > 0 && (running || failed) ? (
        <details className="install-log-panel debug-details" open={failed}>
          <summary className="install-log-summary">
            {failed ? t("error.technicalDetails", { defaultValue: "Technical details" }) : t("musicModels.pack.log", { defaultValue: "Install log" })}
          </summary>
          <pre className="install-log-terminal">{[job.error, ...job.log].filter(Boolean).join("\n")}</pre>
        </details>
      ) : null}
    </div>
  );
}
