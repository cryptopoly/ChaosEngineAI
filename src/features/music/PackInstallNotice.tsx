/**
 * The install notice of a pack one kind of music row needs (the music pack, the sounds pack, ACE Music): above the
 * list, under a row or in the page's first card. Shown only while the pack is missing, installing or failed, and gone
 * once it is installed. A failed install always says why; the log, when there is one, uses the same terminal panel as
 * the other install jobs. The caller supplies the pack's name and what it is for.
 */
import { useTranslation } from "react-i18next";
import type { MusicInstallJob, MusicSoundRuntime } from "../../types";

export interface PackInstallNoticeProps {
  pack: Pick<MusicSoundRuntime, "installed" | "unavailableReason"> | null | undefined;
  job: MusicInstallJob | null | undefined;
  /** The notice's heading ("Install the sounds pack"). */
  title: string;
  /** The button's words where they are not the heading. */
  action?: string;
  failedTitle: string;
  body: string;
  /** Part of a card that is a box already. */
  inCard?: boolean;
  onInstall: () => void;
  onCancel: () => void;
}

export function PackInstallNotice({ pack, job, title, action = title, failedTitle, body, inCard = false, onInstall, onCancel }: PackInstallNoticeProps) {
  const { t } = useTranslation("studio");
  const running = Boolean(job?.running);
  const failed = Boolean(job?.error) && !running;
  if (!pack || pack.unavailableReason || (pack.installed && !running && !failed)) return null;
  const percent = Math.max(0, Math.min(100, Math.round(job?.percent ?? 0)));
  const log = job && job.log.length > 0 && (running || failed) ? job.log : null;

  return (
    <div className={`music-pack-banner${failed ? " callout error" : inCard ? "" : " callout quiet"}`}>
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
              {failed ? t("error.retry", { defaultValue: "Retry" }) : action}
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
      {failed ? <p role="alert">{job?.error}</p> : null}
      {failed && log ? <p className="muted-text">{t("musicModels.pack.failedBody", { defaultValue: "The details are below. You can try again." })}</p> : null}
      {log ? (
        <details className="install-log-panel debug-details" open={failed}>
          <summary className="install-log-summary">
            {failed ? t("error.technicalDetails", { defaultValue: "Technical details" }) : t("musicModels.pack.log", { defaultValue: "Install log" })}
          </summary>
          <pre className="install-log-terminal">{log.join("\n")}</pre>
        </details>
      ) : null}
    </div>
  );
}
