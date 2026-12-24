/**
 * The run's status card (D0230, design review M6): under the step line on every project tab while "Do the rest" (or
 * an older lead run) works or has stopped. Written by the app from the run and the job queue; one button. Once the run
 * has stopped or finished it lists the Writer's picks per step on one line, each a link to its step, and folds what the
 * run noticed (ST-17).
 */
import { useContext } from "react";
import { useTranslation } from "react-i18next";
import type { LeadNote, RestStepId } from "../../../api/storyboardLead";
import type { KeepGoingRun } from "../../../types";
import { formatTimeLeft } from "../../chat/keepGoing";
import { CloseIcon } from "../../../components/icons/ActionIcons";
import type { LeadPause } from "./leadPause";
import { LipSyncGapContext, LipSyncGapHelp, lipSyncGapText } from "../LipSyncGap";
import { jobWhatText } from "./jobWhat";
import { pauseShort, sizeName, type PauseFacts } from "./leadPauseText";
import { minutesLeft, type LeadStatus } from "./leadStatus";
import { RunDetails } from "./RunDetails";
import type { RunPicks } from "./runNotes";
import "./lead.css";

type T = ReturnType<typeof useTranslation>["t"];

/** The sentence after "Do the rest ·". */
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
      const making = jobWhatText(t as never, status.jobWhat);
      const what = making
        ? minutes !== null
          ? t("lead.status.renderingEta", { defaultValue: "Making {what} · about {minutes} min left.", what: making, minutes })
          : t("lead.status.rendering", { defaultValue: "Making {what}.", what: making })
        : t("lead.status.renderingPlain", { defaultValue: "A render is running." });
      return status.resting ? `${what} ${t("lead.status.resting", { defaultValue: "The writer is resting." })}` : what;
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
      if (status.finishing) {
        return t("lead.status.finishing", { defaultValue: "Stopping. What is being made now is finished first; nothing starts after it." });
      }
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
  /** The name of the step a stopped run stopped on. */
  step?: string | null;
  facts: PauseFacts;
  busy: boolean;
  onStop: () => void;
  /** Carry on where the run stopped. */
  onCarryOn: () => void;
  /** Opens Export; null on the Export step, where it would do nothing (ST-16). */
  onExport: (() => void) | null;
  /** A pause's own fix, done from the card: the size that fits, the chat model loaded, a chat model to get. */
  onUseSize: (resolution: string) => void;
  onReload: () => void;
  onGet: () => void;
  /** Hides a stopped run's card until the run changes. */
  onDismiss?: () => void;
  /** A stopped or finished run's notes: the Writer's picks per step and what the run noticed. */
  picks?: readonly RunPicks[];
  notes?: readonly LeadNote[];
  stepNames?: Record<RestStepId, string>;
  onStep?: (step: RestStepId) => void;
  /** D0260: the film's lines said in their clips and spoken by a voice, said while a run goes and once it ends. */
  lines?: { inClip: number; voice: number };
  /** The clips in the film that are draft size, said once the run has finished (ST-18). */
  draftClips?: number;
  /** B1572: why the last Carry on was refused (the backend's sentence), shown on the card instead of nowhere. */
  error?: string | null;
  /** Whether the writer (the chat model) is loaded: a refused Carry on then offers to load it. */
  writerLoaded?: boolean;
}

/** One of the run's own notes, in the owner's words. */
export function noteText(t: T, note: LeadNote): string {
  switch (note.code) {
    case "no-music":
      return t("lead.notes.noMusicGet", { defaultValue: "The film has no music: nothing on this computer can make it yet. Get a music model and its pack under Music and Audio > Models." });
    case "cast-words":
      return note.why === "not-made"
        ? t("lead.notes.castNotMade", {
          defaultValue: "{n, plural, one {# picture was} other {# pictures were}} made before the cast picture, so the cast went in as words only.",
          n: Number(note.shots ?? 0),
        })
        : t("lead.notes.castWords", {
          defaultValue: "{n, plural, one {# picture was} other {# pictures were}} made without the cast picture: the pictures model cannot use one.",
          n: Number(note.shots ?? 0),
        });
    case "tries":
      return t("lead.notes.tries", { defaultValue: "Shot {shot} took {tries} tries.", shot: note.shot, tries: note.tries });
    default:
      return t("lead.notes.failed", {
        defaultValue: "{n, plural, one {Shot {list} failed} other {Shots {list} failed}} and still {n, plural, one {needs} other {need}} a look.",
        n: Array.isArray(note.shots) ? note.shots.length : 1,
        list: Array.isArray(note.shots) ? note.shots.join(", ") : String(note.shots ?? ""),
      });
  }
}

/**
 * The run's own small card under the step line (design review M6): the step line and its Back and Next stay on every
 * step, and this says what "Do the rest" (or an older lead run) is doing, with one button that solves a pause.
 */
export function LeadStatusLine({
  status, run, pause, step = null, facts, busy, onStop, onCarryOn, onExport, onUseSize, onReload, onGet, onDismiss,
  picks = [], notes = [], stepNames, onStep, lines, draftClips = 0, error = null, writerLoaded = true,
}: LeadStatusLineProps) {
  const { t } = useTranslation("studio");
  const gap = useContext(LipSyncGapContext)?.gap;
  const left = run?.grant?.mode === "auto" ? formatTimeLeft(run.grant.secondsLeft) : null;
  const stoppable = status.active || status.state === "thinking" || status.state === "rendering" || status.state === "approval";
  const halted = status.state === "paused" || status.state === "blocked" || status.state === "question";
  const name = t("flow.rest.name", { defaultValue: "Do the rest" });
  const where = halted && step ? ` · ${step}` : "";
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
  } else if (status.state === "finished" && onExport) {
    button = { label: t("lead.status.export", { defaultValue: "Export" }), onClick: onExport };
  }
  // B1572: a Carry on refused for want of a writer offers to load it; Carry on comes back once it is loaded.
  if (error && !writerLoaded && button?.onClick === onCarryOn) {
    button = { label: t("lead.pause.fix.load", { defaultValue: "Load the chat model" }), onClick: onReload };
  }
  const stopped = halted || status.state === "finished";
  return (
    <div className={`stage-rail__panel lead-status lead-status--${status.state}`} data-testid="lead-status">
      <p className="sr-only" role="status" aria-live="polite">{`${name}${where} · ${said}`}</p>
      <p className="stage-rail__message">
        <strong>{name}</strong>
        {`${where} · `}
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
      {error ? <p className="plan-error lead-status__error" role="alert" data-testid="run-error">{error}</p> : null}
      {gap && error === lipSyncGapText(gap) ? <LipSyncGapHelp /> : null}
      {lines && lines.inClip > 0 && (status.active || status.state === "finished") ? (
        <p className="muted-text lead-status__lines" data-testid="run-lines">
          {t("lead.status.lines", {
            defaultValue: "{inClip, plural, one {# line is said in its clip} other {# lines are said in their clips}} by the people in the picture; {voice, plural, =0 {no line is spoken by a voice.} one {# is spoken by a voice.} other {# are spoken by a voice.}}",
            inClip: lines.inClip, voice: lines.voice,
          })}
        </p>
      ) : null}
      {status.state === "finished" && draftClips > 0 ? (
        <p className="muted-text lead-status__lines" data-testid="run-drafts">
          {t("lead.status.drafts", {
            defaultValue: "{n, plural, one {# clip is draft size. Export can make it again at full size.} other {# clips are draft size. Export can make them again at full size.}}",
            n: draftClips,
          })}
        </p>
      ) : null}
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
      {halted && pause?.details ? <RunDetails key={pause.details} text={pause.details} /> : null}
      {stopped && picks.length > 0 ? (
        <p className="lead-status__picks" data-testid="run-picks">
          {t("lead.notes.picksTitle", { defaultValue: "Writer's picks:" })}
          {picks.map((pick) => {
            const step = stepNames?.[pick.step] ?? pick.step;
            const text = t("lead.notes.pickOn", { defaultValue: "{step} ({n})", step, n: pick.n });
            const title = t("lead.notes.picks", {
              defaultValue: "{n, plural, one {# Writer's pick} other {# Writer's picks}} on {step}",
              n: pick.n, step,
            });
            return onStep
              ? <button key={pick.step} type="button" className="lead-link" onClick={() => onStep(pick.step)} title={title}>{text}</button>
              : <span key={pick.step} title={title}>{text}</span>;
          })}
        </p>
      ) : null}
      {stopped && notes.length > 0 ? (
        // Folded, so the card stays small on every step; open when a shot failed, which needs the owner.
        <details className="lead-status__notes" data-testid="run-notes" open={notes.some((note) => note.code === "failed")}>
          <summary>{t("lead.notes.count", { defaultValue: "{n, plural, one {# note} other {# notes}}", n: notes.length })}</summary>
          <ul>
            {notes.map((note, index) => <li key={`note-${index}`}>{noteText(t, note)}</li>)}
          </ul>
        </details>
      ) : null}
    </div>
  );
}
