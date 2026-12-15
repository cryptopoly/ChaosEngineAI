/**
 * The run's status card (D0230, design review M6): under the step line on every project tab while "Do the rest" (or
 * an older lead run) works or has stopped. Written by the app from the run and the job queue; one button.
 */
import { useTranslation } from "react-i18next";
import type { KeepGoingRun } from "../../../types";
import { formatTimeLeft } from "../../chat/keepGoing";
import { CloseIcon } from "../../../components/icons/ActionIcons";
import type { LeadPause } from "./leadPause";
import { pauseShort, sizeName, type PauseFacts } from "./leadPauseText";
import { minutesLeft, type LeadStatus } from "./leadStatus";
import "./lead.css";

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

export interface LeadStatusLineProps {
  status: LeadStatus;
  run: KeepGoingRun | null;
  /** Why the run is paused and what solves it. */
  pause: LeadPause | null;
  facts: PauseFacts;
  busy: boolean;
  onStop: () => void;
  /** Carry on where the run stopped. */
  onCarryOn: () => void;
  onExport: () => void;
  /** A pause's own fix, done from the card: the size that fits, the chat model loaded, a chat model to get. */
  onUseSize: (resolution: string) => void;
  onReload: () => void;
  onGet: () => void;
  /** Hides a stopped run's card until the run changes. */
  onDismiss?: () => void;
}

/**
 * The run's own small card under the step line (design review M6): the step line and its Back and Next stay on every
 * step, and this says what "Do the rest" (or an older lead run) is doing, with one button that solves a pause.
 */
export function LeadStatusLine({ status, run, pause, facts, busy, onStop, onCarryOn, onExport, onUseSize, onReload, onGet, onDismiss }: LeadStatusLineProps) {
  const { t } = useTranslation("studio");
  const left = run?.grant?.mode === "auto" ? formatTimeLeft(run.grant.secondsLeft) : null;
  const stoppable = status.active || status.state === "thinking" || status.state === "rendering";
  const name = run?.job === "rest" || !run
    ? t("flow.rest.name", { defaultValue: "Do the rest" })
    : t("lead.name", { defaultValue: "Lead" });
  // What a screen reader is told when the state changes: the sentence, without the minutes left. The time and the
  // buttons are outside the live region, so a minute passing is not read out again.
  const said = leadSentence(t, { ...status, etaSeconds: null }, pause, facts);
  let button: { label: string; onClick: () => void } | null = null;
  if (status.state === "question") {
    button = { label: t("lead.status.carryOn", { defaultValue: "Carry on" }), onClick: onCarryOn };
  } else if (status.state === "paused" || status.state === "blocked") {
    const fitsAt = pause?.fix === "useSize" ? pause.fitsAt ?? null : null;
    button = fitsAt
      ? { label: t("lead.pause.fix.useSize", { defaultValue: "Use {size}", size: sizeName(fitsAt) }), onClick: () => onUseSize(fitsAt) }
      : pause?.fix === "get"
        ? { label: t("lead.pause.fix.get", { defaultValue: "Get a chat model" }), onClick: onGet }
        : pause?.fix === "reload"
          ? { label: pause.kind === "notLoaded" ? t("lead.pause.fix.load", { defaultValue: "Load the chat model" }) : t("lead.pause.fix.reload", { defaultValue: "Load the model again" }), onClick: onReload }
          : { label: t("lead.status.carryOn", { defaultValue: "Carry on" }), onClick: onCarryOn };
  } else if (status.state === "finished") {
    button = { label: t("lead.status.export", { defaultValue: "Export" }), onClick: onExport };
  }
  const stopped = status.state === "paused" || status.state === "blocked" || status.state === "finished" || status.state === "question";
  return (
    <div className={`stage-rail__panel lead-status lead-status--${status.state}`} data-testid="lead-status">
      <p className="sr-only" role="status" aria-live="polite">{`${name} · ${said}`}</p>
      <p className="stage-rail__message">
        <strong>{name}</strong>
        {" · "}
        {leadSentence(t, status, pause, facts)}
        {left && status.active ? (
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
        {button ? (
          <button type="button" className="primary-button stage-rail__button" disabled={busy} onClick={button.onClick}>{button.label}</button>
        ) : null}
        {stoppable ? (
          <button type="button" className="secondary-button stage-rail__button" disabled={busy} onClick={onStop}>
            {t("lead.status.stop", { defaultValue: "Stop" })}
          </button>
        ) : null}
        {stopped && onDismiss ? (
          <button type="button" className="icon-button lead-status__dismiss" aria-label={t("storyboard.dismiss", { defaultValue: "Dismiss" })} onClick={onDismiss}>
            <CloseIcon aria-hidden="true" />
          </button>
        ) : null}
      </span>
    </div>
  );
}
