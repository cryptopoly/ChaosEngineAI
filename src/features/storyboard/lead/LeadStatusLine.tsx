/**
 * The lead's one status line (D0230): under the navigation row on every project tab, in place of the stage's
 * sentence while the lead is not idle. Written by the app from the run and the job queue; one button.
 */
import { useTranslation } from "react-i18next";
import type { KeepGoingRun } from "../../../types";
import { stopReason } from "../../chat/ChatKeepGoing";
import { formatTimeLeft } from "../../chat/keepGoing";
import { minutesLeft, type LeadStatus } from "./leadStatus";

type T = ReturnType<typeof useTranslation>["t"];

/** The sentence after "Lead ·". */
export function leadSentence(t: T, tChat: T, status: LeadStatus, run: KeepGoingRun | null): string {
  switch (status.state) {
    case "setup":
      return t("lead.status.setup", { defaultValue: "Waiting for you to check the setup." });
    case "approval":
      return t("lead.status.approval", {
        defaultValue: "{n, plural, one {Needs your OK to make # thing.} other {Needs your OK to make # things.}}",
        n: status.planItems ?? 1,
      });
    case "rendering": {
      const minutes = minutesLeft(status.etaSeconds);
      const what = status.jobPhase
        ? minutes !== null
          ? t("lead.status.renderingEta", { defaultValue: "Making {what} · about {minutes} min left.", what: status.jobPhase, minutes })
          : t("lead.status.rendering", { defaultValue: "Making {what}.", what: status.jobPhase })
        : t("lead.status.renderingPlain", { defaultValue: "A render is running." });
      return status.resting ? `${what} ${t("lead.status.resting", { defaultValue: "The lead is resting." })}` : what;
    }
    case "thinking":
      return t("lead.status.thinking", { defaultValue: "Working out the next step…" });
    case "question":
      return t("lead.status.question", { defaultValue: "Has a question for you." });
    case "finished":
      return t("lead.status.finished", { defaultValue: "The film is finished." });
    case "paused":
    case "blocked":
      return t("lead.status.paused", { defaultValue: "Paused: {reason}", reason: run ? stopReason(tChat, run) : "" });
    default:
      return "";
  }
}

export interface LeadStatusLineProps {
  status: LeadStatus;
  run: KeepGoingRun | null;
  busy: boolean;
  /** True on the Overview tab, where the lead column itself has the answer box and the approval choice. */
  onOverview: boolean;
  onStop: () => void;
  onOpenLead: () => void;
  onExport: () => void;
}

export function LeadStatusLine({ status, run, busy, onOverview, onStop, onOpenLead, onExport }: LeadStatusLineProps) {
  const { t } = useTranslation("studio");
  const { t: tChat } = useTranslation("chat");
  const left = run?.grant?.mode === "auto" ? formatTimeLeft(run.grant.secondsLeft) : null;
  const stoppable = status.active || status.state === "thinking" || status.state === "rendering";
  let button: { label: string; onClick: () => void; primary: boolean } | null = null;
  if (status.state === "approval") {
    button = { label: t("lead.status.review", { defaultValue: "Review" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "setup") {
    button = { label: t("lead.status.checkSetup", { defaultValue: "Check the setup" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "question") {
    button = { label: t("lead.status.answer", { defaultValue: "Answer" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "paused" || status.state === "blocked") {
    button = { label: t("lead.status.carryOn", { defaultValue: "Carry on" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "finished") {
    button = { label: t("lead.status.export", { defaultValue: "Export" }), onClick: onExport, primary: true };
  }
  return (
    <div className={`stage-rail__panel lead-status lead-status--${status.state}`} role="status" aria-live="polite" data-testid="lead-status">
      <p className="stage-rail__message">
        <strong>{t("lead.name", { defaultValue: "Lead" })}</strong>
        {" · "}
        {leadSentence(t, tChat, status, run)}
        {left && status.active ? (
          <span className="lead-status__grant">
            {" "}
            {t("lead.status.carrying", {
              defaultValue: "Carrying on without asking · {hours} h {minutes} min left.",
              hours: left.hours,
              minutes: left.minutes,
            })}
          </span>
        ) : null}
      </p>
      <span className="lead-status__buttons">
        {button && !(onOverview && button.onClick === onOpenLead) ? (
          <button type="button" className="primary-button stage-rail__button" onClick={button.onClick}>{button.label}</button>
        ) : null}
        {stoppable ? (
          <button type="button" className="secondary-button stage-rail__button" disabled={busy} onClick={onStop}>
            {t("lead.status.stop", { defaultValue: "Stop" })}
          </button>
        ) : null}
      </span>
    </div>
  );
}
