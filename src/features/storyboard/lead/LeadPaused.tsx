/**
 * The paused box of the lead column (D0230): the reason in one plain sentence, then the one button that solves it
 * (a size that fits, the chat model loaded again, a fresh thread), else Carry on with the choice of how renders are
 * approved. A raw error is under Details. The status line above is the live region, so this box is not one: the
 * pause is read out once.
 */
import { useTranslation } from "react-i18next";
import { KEEP_GOING_MAX_HOURS, clampHours } from "../../chat/keepGoing";
import type { LeadGrant } from "../../../api/storyboardLead";
import type { LeadPause } from "./leadPause";
import { pauseFull, sizeName, type PauseFacts } from "./leadPauseText";

export interface LeadPausedProps {
  pause: LeadPause;
  facts: PauseFacts;
  busy: boolean;
  hours: number;
  onHours: (hours: number) => void;
  onUseSize: (resolution: string) => void;
  onReload: () => void;
  onCarryOn: (grant: LeadGrant, hours: number) => void;
  onFresh: () => void;
}

export function LeadPaused({ pause, facts, busy, hours, onHours, onUseSize, onReload, onCarryOn, onFresh }: LeadPausedProps) {
  const { t } = useTranslation("studio");
  return (
    <div className="lead-panel__paused" data-pause={pause.kind}>
      <p>{pauseFull(t, pause, facts)}</p>
      {pause.fix === "useSize" && pause.fitsAt ? (
        <div className="lead-panel__carry">
          <button type="button" className="primary-button" disabled={busy} onClick={() => onUseSize(pause.fitsAt as string)}>
            {t("lead.pause.fix.useSize", { defaultValue: "Use {size}", size: sizeName(pause.fitsAt) })}
          </button>
        </div>
      ) : pause.fix === "reload" ? (
        <div className="lead-panel__carry">
          <button type="button" className="primary-button" disabled={busy} onClick={onReload}>
            {t("lead.pause.fix.reload", { defaultValue: "Load the model again" })}
          </button>
        </div>
      ) : pause.fix === "fresh" ? (
        <div className="lead-panel__carry">
          <button type="button" className="primary-button" disabled={busy} onClick={onFresh}>
            {t("lead.paused.fresh", { defaultValue: "Start a fresh lead thread" })}
          </button>
        </div>
      ) : (
        <div className="lead-panel__carry">
          <button type="button" className="primary-button" disabled={busy} onClick={() => onCarryOn("manual", hours)}>
            {t("lead.status.carryOn", { defaultValue: "Carry on" })}
          </button>
          <span className="lead-panel__auto">
            <button type="button" className="secondary-button" disabled={busy} onClick={() => onCarryOn("auto", clampHours(hours))}>
              {t("lead.paused.carryAuto", { defaultValue: "Carry on without asking" })}
            </button>
            <label className="lead-panel__hours">
              {t("lead.paused.hoursLabel", { defaultValue: "Hours" })}
              <input type="number" className="text-input" min={1} max={KEEP_GOING_MAX_HOURS} value={hours} onChange={(e) => onHours(Number(e.target.value))} />
            </label>
          </span>
          <small className="lead-panel__carry-note">
            {t("lead.paused.carryNote", { defaultValue: "Carry on asks before each render. Without asking, it works for the hours you give and stops when it needs you." })}
          </small>
        </div>
      )}
      {pause.details ? (
        <details className="lead-panel__details">
          <summary>{t("lead.pause.details", { defaultValue: "Details" })}</summary>
          <pre>{pause.details}</pre>
        </details>
      ) : null}
    </div>
  );
}
