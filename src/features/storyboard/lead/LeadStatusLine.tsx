/**
 * The lead's one status line (D0230): under the navigation row on every project tab, in place of the stage's
 * sentence while the lead is not idle. Written by the app from the run and the job queue; one button.
 */
import { useTranslation } from "react-i18next";
import type { KeepGoingRun } from "../../../types";
import { formatTimeLeft } from "../../chat/keepGoing";
import type { LeadBefore } from "./leadGate";
import type { LeadPause } from "./leadPause";
import { pauseShort, sizeName, type PauseFacts } from "./leadPauseText";
import { minutesLeft, type LeadStatus } from "./leadStatus";

type T = ReturnType<typeof useTranslation>["t"];

/** The sentence after "Lead ·". */
export function leadSentence(t: T, status: LeadStatus, pause: LeadPause | null, facts: PauseFacts): string {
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
      return status.stopCode === "complete_rest"
        ? t("flow.rest.finished", { defaultValue: "Everything before Export is done. Check the film and export it." })
        : t("lead.status.finished", { defaultValue: "The film is finished." });
    case "paused":
    case "blocked":
      return pause ? pauseShort(t, pause, facts) : t("lead.pause.short.other", { defaultValue: "Paused." });
    default:
      return "";
  }
}

/** The sentence after "Lead ·" before the lead has a run. */
export function beforeSentence(t: T, before: LeadBefore): string {
  if (before === "writing") return t("lead.status.writing", { defaultValue: "Writing the shots…" });
  if (before === "shots") return t("lead.status.shots", { defaultValue: "Has a shot list for you to check." });
  return t("lead.status.setup", { defaultValue: "Waiting for you to check the setup." });
}

export interface LeadStatusLineProps {
  status: LeadStatus;
  /** Before the lead has a run: what it is at (`leadBefore`). */
  before?: LeadBefore | null;
  run: KeepGoingRun | null;
  /** Why the lead is paused and what solves it. */
  pause: LeadPause | null;
  facts: PauseFacts;
  busy: boolean;
  /** True on the Overview tab, where the lead column itself has the answer box and the approval choice. */
  onOverview: boolean;
  onStop: () => void;
  onOpenLead: () => void;
  /** Carry on from the line itself ("Do the rest for me" carries on where it stopped); absent: it opens the lead. */
  onCarryOn?: () => void;
  onExport: () => void;
  /** A pause's own fix, done from the line: the size that fits, the chat model loaded again. */
  onUseSize: (resolution: string) => void;
  onReload: () => void;
}

export function LeadStatusLine({ status, before = null, run, pause, facts, busy, onOverview, onStop, onOpenLead, onCarryOn, onExport, onUseSize, onReload }: LeadStatusLineProps) {
  const { t } = useTranslation("studio");
  const left = run?.grant?.mode === "auto" ? formatTimeLeft(run.grant.secondsLeft) : null;
  const stoppable = status.active || status.state === "thinking" || status.state === "rendering";
  const name = t("lead.name", { defaultValue: "Lead" });
  // What a screen reader is told when the lead's state changes: the sentence, without the minutes left. The time and
  // the buttons are outside the live region, so a minute passing is not read out again.
  const said = before ? beforeSentence(t, before) : leadSentence(t, { ...status, etaSeconds: null }, pause, facts);
  let button: { label: string; onClick: () => void; primary: boolean } | null = null;
  if (before === "shots") {
    button = { label: t("lead.status.review", { defaultValue: "Review" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "approval") {
    button = { label: t("lead.status.review", { defaultValue: "Review" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "question") {
    button = { label: t("lead.status.answer", { defaultValue: "Answer" }), onClick: onOpenLead, primary: true };
  } else if (status.state === "paused" || status.state === "blocked") {
    // The one button that solves the pause; the lead column has the same one, so on Overview the line has none.
    const fitsAt = pause?.fix === "useSize" ? pause.fitsAt ?? null : null;
    button = fitsAt
      ? { label: t("lead.pause.fix.useSize", { defaultValue: "Use {size}", size: sizeName(fitsAt) }), onClick: () => onUseSize(fitsAt), primary: true }
      : pause?.fix === "reload"
        ? { label: t("lead.pause.fix.reload", { defaultValue: "Load the model again" }), onClick: onReload, primary: true }
        : pause?.fix === "fresh"
          ? { label: t("lead.paused.fresh", { defaultValue: "Start a fresh lead thread" }), onClick: onOpenLead, primary: true }
          : { label: t("lead.status.carryOn", { defaultValue: "Carry on" }), onClick: onCarryOn ?? onOpenLead, primary: true };
  } else if (status.state === "finished") {
    button = { label: t("lead.status.export", { defaultValue: "Export" }), onClick: onExport, primary: true };
  }
  return (
    <div className={`stage-rail__panel lead-status lead-status--${before ?? status.state}`} data-testid="lead-status">
      <p className="sr-only" role="status" aria-live="polite">{`${name} · ${said}`}</p>
      <p className="stage-rail__message">
        <strong>{name}</strong>
        {" · "}
        {before ? beforeSentence(t, before) : leadSentence(t, status, pause, facts)}
        {left && status.active && !onOverview ? (
          <span className="lead-status__grant">
            {" "}
            {t("lead.status.carrying", {
              defaultValue: "Keeps going by itself · {hours} h {minutes} min left.",
              hours: left.hours,
              minutes: left.minutes,
            })}
          </span>
        ) : null}
      </p>
      <span className="lead-status__buttons">
        {button && !(onOverview && status.state !== "finished") ? (
          <button type="button" className="primary-button stage-rail__button" disabled={busy} onClick={button.onClick}>{button.label}</button>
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
