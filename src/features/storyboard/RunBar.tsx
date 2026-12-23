/**
 * The Storyboard tab's run bar (D-65 4.6): sticky at the bottom of the tab. What needs a take, the draft-or-final
 * choice in sizes and time (audit change 2), the estimate for the one primary action (time, peak memory, disk;
 * Estimated until a run here measures it), a red state with an acknowledgement when it will not fit, and the batch
 * progress with Cancel while a batch runs. There is one primary action at a time (audit change 11): Make missing,
 * Make drafts (`primaryPass` in storyboardLogic decides) or, when nothing is missing, the final pass on the chosen
 * shots. Every other way to make shots sits under "More ways to make". Shots with no prompt yet are left out of
 * Make; the bar names them and opens the first one to write it.
 */
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardEstimate, StoryboardPassEstimate } from "../../api/storyboard";
import { RunEstimateStrip, formatDuration, memoryRisk } from "../../components/RunEstimateStrip";
import type { JobProgress, StoryboardBatchRecord, StoryboardPausedProgress, StoryboardQuality } from "../../types";
import { BatchBar } from "./BatchBar";
import { PausedBatchBar } from "./PausedBatchBar";
import { draftChoiceText, finalChoiceText, sizeText, startChoice } from "./qualityText";
import { missingLines, modelsMissingReason, type PrimaryPass } from "./storyboardLogic";
import { passWhat, tooLongText } from "./runBarText";
import "./quality.css";
import { useLeadHold } from "./lead/LeadHold";

export interface RunBarProps {
  missing: number;
  /** Numbers (1-based) of the shots Make leaves out because they have no prompt yet. */
  unwritten?: number[];
  /** Opens the first of those shots' editor. */
  onWriteShot?: () => void;
  stills: number;
  stale: number;
  unlocked: number;
  estimate: StoryboardEstimate | null;
  batch: StoryboardBatchRecord | null;
  batchProgress?: JobProgress | StoryboardPausedProgress | null;
  running: boolean;
  busy: boolean;
  onMakeMissing: () => void;
  onMakeAll: () => void;
  onCancel: () => void;
  /** Shots chosen for final, and how many of them the final pass would redo. */
  kept?: number;
  finalShots?: number;
  onMakeDrafts?: (withClips: boolean) => void;
  onFinalPass?: () => void;
  /** Which button is primary (`primaryPass`); left out, Make missing is. */
  primary?: PrimaryPass;
  /** Pause and resume (S-M2): a paused batch shows its own bar with Resume and Cancel. */
  onPause?: () => void;
  onResume?: () => void;
  pausing?: boolean;
  /** `guide.quality`: the film's size and the draft size, so the bar says what each choice makes. */
  quality?: StoryboardQuality | null;
  /** Runs waiting for the running one to end ("1 more run waiting"), and how to cancel them. */
  waiting?: number;
  onCancelWaiting?: () => void;
  /** Shorten these shots to the longest clip that fits this computer's memory at the film's size (one Undo step). */
  onShorten?: (shotIds: string[], seconds: number) => void;
}

export type TFn = (key: string, options: Record<string, unknown>) => string;

/**
 * The Make drafts tooltip: the draft model, its size and the time per draft. The run bar and the Overview's next-step
 * card both use it, so they say the same numbers (S-O). Undefined until the estimate names the draft model.
 */
export function draftPassTitle(t: TFn, draft: StoryboardPassEstimate | null | undefined): string | undefined {
  if (!draft?.imageModel) return undefined;
  const base = t("board.passes.draftTitleChoose", {
    defaultValue: "Quick stills with {model} at {width} × {height}. Choose the shots you like for final, then run the final pass.",
    model: draft.imageModel,
    width: draft.width,
    height: draft.height,
  });
  if (draft.stillSeconds == null || !draft.stills) return base;
  const per = t("board.passes.draftPer", {
    defaultValue: "About {time} per draft.",
    time: formatDuration(t, draft.stillSeconds / draft.stills),
  });
  return `${base} ${per}`;
}

export function RunBar(props: RunBarProps) {
  const { missing, stills, stale, unlocked, estimate, batch, batchProgress, running, busy, onMakeMissing, onMakeAll, onCancel } = props;
  const { kept = 0, finalShots = 0, quality, unwritten = [] } = props;
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const [ack, setAck] = useState(false);
  const [withClips, setWithClips] = useState(false);
  const hold = useLeadHold();
  if (running && batch) {
    return (
      <div className="run-bar run-bar--running">
        <BatchBar batch={batch} progress={(batchProgress as JobProgress | null) ?? null} onCancel={onCancel} onPause={props.onPause} pausing={props.pausing} waiting={props.waiting} onCancelWaiting={props.onCancelWaiting} />
      </div>
    );
  }
  if (batch?.state === "paused" && props.onResume) {
    return (
      <div className="run-bar run-bar--running">
        <PausedBatchBar batch={batch} progress={batchProgress ?? null} busy={busy} hold={hold} onResume={props.onResume} onCancel={onCancel} />
      </div>
    );
  }
  const risk = memoryRisk(estimate?.peakGb ?? null, estimate?.totalGb ?? null, "safe");
  const blockedByRisk = risk === "danger" && !ack;
  // FU-474: the sentences listed above say which model is not installed; Make stays off until it is.
  // The lead holds the project while it works (D0230): the same sentence turns every start off.
  const noModelReason = hold ?? modelsMissingReason(estimate);
  const seconds = estimate?.seconds ?? null;
  const draft = estimate?.passes?.draft;
  const final = estimate?.passes?.final;

  const canDrafts = missing > 0 && Boolean(props.onMakeDrafts);
  const draftsPrimary = canDrafts && props.primary === "drafts";
  const makePrimary = missing > 0 && !draftsPrimary;
  const finalPrimary = missing === 0 && finalShots > 0 && Boolean(props.onFinalPass);

  const makeLabel =
    missing === 0
      ? t("runBar.makeNone", { defaultValue: "Make missing" })
      : seconds != null
        ? t("runBar.makeTimed", {
            defaultValue: "Make {n} missing · about {time}",
            n: missing,
            time: formatDuration(tf, seconds),
          })
        : t("runBar.make", { defaultValue: "Make {n} missing", n: missing });
  const need =
    missing === 0
      ? unwritten.length > 0
        ? null
        : t("board.estimate.none", { defaultValue: "Every unlocked shot has a take." })
      : stills > 0
        ? t("runBar.needStills", {
            defaultValue: "{n, plural, one {# shot needs work} other {# shots need work}}: {stills, plural, one {# has a still and needs its clip} other {# have a still and need their clip}}",
            n: missing,
            stills,
          })
        : t("board.estimate.need", {
            defaultValue: "{n, plural, one {# shot needs a new take} other {# shots need a new take}}",
            n: missing,
          });

  const draftSeconds = draft?.seconds != null ? draft.seconds + (withClips ? (draft.clipSeconds ?? 0) : 0) : null;
  const draftLabel =
    missing > 0 && draftSeconds != null
      ? t("board.passes.draftTimed", { defaultValue: "Make drafts · about {time}", time: formatDuration(tf, draftSeconds) })
      : t("board.passes.draft", { defaultValue: "Make drafts" });
  const finalSeconds = final && !final.assumedAllKept && finalShots > 0 ? final.seconds : null;
  const finalLabel =
    finalSeconds != null
      ? t("board.passes.finalChosenTimed", {
          defaultValue: "Final pass on {n, plural, one {# chosen shot} other {# chosen shots}} · about {time}",
          n: finalShots,
          time: formatDuration(tf, finalSeconds),
        })
      : t("board.passes.finalChosen", {
          defaultValue: "Final pass on {n, plural, one {# chosen shot} other {# chosen shots}}",
          n: finalShots,
        });
  const finalTitle = final?.imageModel
    ? t("board.passes.finalChosenTitle", {
        defaultValue: "Makes each chosen shot again with {model} at {width} × {height}, then its clip from the new still.",
        model: final.imageModel,
        width: final.width,
        height: final.height,
      })
    : undefined;

  const makeAllBtn = (
    <button
      key="all"
      type="button"
      className="secondary-button"
      disabled={busy || unlocked === 0 || noModelReason !== null}
      title={noModelReason ?? t("board.makeAllTitle", { defaultValue: "Adds a new take to every unlocked shot. Nothing is overwritten." })}
      onClick={onMakeAll}
    >
      {t("board.makeAll", { defaultValue: "Make all unlocked" })}
    </button>
  );
  const makeMissingBtn = (primary: boolean) => (
    <button
      key="missing"
      type="button"
      className={primary ? "primary-button" : "secondary-button"}
      disabled={busy || missing === 0 || blockedByRisk || noModelReason !== null}
      title={noModelReason ?? undefined}
      onClick={onMakeMissing}
    >
      {makeLabel}
    </button>
  );
  const clipsToggle = (
    <label key="clips" className="run-bar__passes-clips">
      <input type="checkbox" checked={withClips} disabled={busy} onChange={(event) => setWithClips(event.target.checked)} />
      {t("board.passes.withClips", { defaultValue: "Drafts with clips" })}
    </label>
  );
  const draftsBtn = (primary: boolean) => (
    <button
      key="drafts"
      type="button"
      className={primary ? "primary-button" : "secondary-button"}
      disabled={busy || noModelReason !== null}
      title={noModelReason ?? draftPassTitle(tf, draft)}
      onClick={() => props.onMakeDrafts?.(withClips)}
    >
      {draftLabel}
    </button>
  );
  const finalBtn = (primary: boolean) => (
    <button
      key="final"
      type="button"
      className={primary ? "primary-button" : "secondary-button"}
      disabled={busy || finalShots === 0 || hold !== null}
      title={hold ?? finalTitle}
      onClick={props.onFinalPass}
    >
      {finalLabel}
    </button>
  );

  // The draft-or-final choice, in sizes and time (audit change 2).
  const choice = missing > 0 && canDrafts ? startChoice(quality, estimate, withClips) : null;
  const finalNote =
    finalShots > 0 && quality?.target
      ? t("runBar.choice.finalPass", {
          defaultValue: "The final pass makes the chosen shots again at {size}, then their clips.",
          size: sizeText(quality.target),
        })
      : null;

  // Each way to make says what it makes: how many stills and clips, with which model, at what size, and how long.
  const target = quality?.target ?? null;
  const every = estimate?.passes?.all;
  const what = {
    missing: estimate ? passWhat(tf, { stills: estimate.stills, clips: estimate.clips, imageModel: estimate.imageModel, videoModel: estimate.videoModel, stillSize: target, clipSize: target, seconds }) : null,
    drafts: draft ? passWhat(tf, { stills: draft.stills, clips: withClips ? draft.clips : 0, imageModel: draft.imageModel, videoModel: draft.videoModel, stillSize: draft, clipSize: draft.clipWidth && draft.clipHeight ? { width: draft.clipWidth, height: draft.clipHeight } : draft, seconds: draftSeconds }) : null,
    all: every ? passWhat(tf, { stills: every.stills, clips: every.clips, imageModel: every.imageModel, videoModel: every.videoModel, stillSize: every, clipSize: every, seconds: every.seconds }) : null,
    final: final ? passWhat(tf, { stills: final.stills, clips: final.clips, imageModel: final.imageModel, videoModel: final.videoModel, stillSize: final, clipSize: final, seconds: final.seconds }) : null,
  };
  const row = (key: string, nodes: ReactNode, line: string | null) => (
    <div key={key} className="run-bar__more-row">
      {nodes}
      {line ? <span className="run-bar__more-what muted-text">{line}</span> : null}
    </div>
  );
  const more: ReactNode[] = [];
  if (missing > 0 && !makePrimary) more.push(row("missing", makeMissingBtn(false), what.missing));
  if (canDrafts && !draftsPrimary) more.push(row("drafts", <>{clipsToggle}{draftsBtn(false)}</>, what.drafts));
  more.push(row("all", makeAllBtn, what.all));
  if (props.onFinalPass && !finalPrimary) more.push(row("final", finalBtn(false), what.final));
  const tooLong = estimate?.tooLong ?? final?.tooLong ?? null;
  const shortenable = tooLong?.longest != null ? tooLong.shotIds : [];
  if (props.onFinalPass && kept === 0) {
    more.push(
      <span key="hint" className="muted-text">
        {t("board.passes.chooseHint", { defaultValue: "Use Choose for final on a shot to put it in the final pass." })}
      </span>,
    );
  }
  // Make missing can be held by the memory check while another button is primary: the acknowledgement lives here then.
  if (missing > 0 && !makePrimary && risk === "danger") {
    more.push(
      <label key="ack" className="check-row run-estimate__ack">
        <input type="checkbox" checked={ack} onChange={(event) => setAck(event.target.checked)} />
        {t("estimate.dangerAck", { defaultValue: "Run anyway. I accept that the backend may crash." })}
      </label>,
    );
  }

  const primaryButton = makePrimary ? makeMissingBtn(true) : draftsPrimary ? (
    <>
      {clipsToggle}
      {draftsBtn(true)}
    </>
  ) : null;
  const stripRisk = makePrimary ? risk : "safe";

  return (
    <div className={`run-bar${stripRisk === "danger" ? " run-bar--danger" : ""}`} role="region" aria-label={t("runBar.label", { defaultValue: "Make shots" })}>
      {need !== null || stale > 0 ? (
        <p className="run-bar__need">
          {need}
          {stale > 0 ? `${need !== null ? " · " : ""}${t("runBar.stale", { defaultValue: "{n} stale", n: stale })}` : ""}
        </p>
      ) : null}
      {unwritten.length > 0 ? (
        <p className="run-bar__unwritten" role="note">
          {t("runBar.noPrompt", {
            defaultValue: "{n, plural, one {Shot {shots} has no prompt yet, so Make leaves it out.} other {Shots {shots} have no prompt yet, so Make leaves them out.}}",
            n: unwritten.length,
            shots: unwritten.join(", "),
          })}{" "}
          {props.onWriteShot ? (
            <button type="button" className="secondary-button" onClick={props.onWriteShot}>
              {t("runBar.writePrompt", { defaultValue: "Write the prompt" })}
            </button>
          ) : null}
        </p>
      ) : null}
      {estimate?.missing.length ? (
        <ul className="run-bar__missing">
          {missingLines(estimate).map((line) => (
            <li key={line} className="muted-text">{line}</li>
          ))}
        </ul>
      ) : null}
      {tooLong ? (
        <div className="callout warning run-bar__too-long" role="note">
          <p>{tooLongText(tf, tooLong)}</p>
          {props.onShorten && tooLong.longest != null && shortenable.length > 0 ? (
            <button type="button" className="secondary-button" disabled={busy || hold !== null} title={hold ?? undefined}
              onClick={() => props.onShorten?.(shortenable, tooLong.longest as number)}>
              {t("runBar.tooLong.shorten", { defaultValue: "Shorten {n, plural, one {it} other {them}} to {longest} s", n: shortenable.length, longest: tooLong.longest })}
            </button>
          ) : null}
        </div>
      ) : null}
      {choice && (choice.draft || choice.final) ? (
        <ul className="run-bar__choice" aria-label={t("runBar.choice.label", { defaultValue: "Drafts or final" })}>
          {choice.draft ? <li className={draftsPrimary ? "is-primary" : undefined}>{draftChoiceText(tf, choice.draft)}</li> : null}
          {choice.final ? <li className={makePrimary ? "is-primary" : undefined}>{finalChoiceText(tf, choice.final)}</li> : null}
        </ul>
      ) : finalNote && missing === 0 ? (
        <p className="run-bar__choice">{finalNote}</p>
      ) : null}
      {missing > 0 ? (
        <RunEstimateStrip
          compactUnknown
          seconds={makePrimary ? seconds : draftSeconds}
          peakGb={makePrimary ? (estimate?.peakGb ?? null) : null}
          totalGb={makePrimary ? (estimate?.totalGb ?? null) : null}
          cardMemoryUnknown={makePrimary && estimate?.cardMemoryUnknown}
          diskMb={makePrimary ? (estimate?.diskMb ?? null) : null}
          basis={makePrimary ? (seconds != null || estimate?.peakGb != null ? (estimate?.basis ?? null) : null) : (draft?.basis ?? null)}
          risk={stripRisk}
          chatUnloads={makePrimary && estimate?.room === "chat-unloads"}
          ack={makePrimary ? { checked: ack, onChange: setAck } : undefined}
          action={<div className="board-estimate__actions">{primaryButton}</div>}
        />
      ) : finalPrimary ? (
        <div className="run-bar__primary">{finalBtn(true)}</div>
      ) : null}
      <details className="run-bar__more">
        <summary>{t("runBar.more", { defaultValue: "More ways to make" })}</summary>
        <div className="run-bar__more-body">{more}</div>
      </details>
    </div>
  );
}
