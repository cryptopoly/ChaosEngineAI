/**
 * The step line (the step flow, schema 4; audit change 1 before it), under the step bar: "Step 3 of 8", the step's
 * one sentence and one button, then Back and Next to the steps either side. The step in view is the one picked on the
 * bar, else the current one. The sentence and the action code come from the backend (`guide.stages`); the button
 * opens the step that does the work, or starts the same batch the run bar would. A button that would only open the
 * screen already open is left out (B1400); the sentence stays.
 */
import { useContext } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardGuide, StoryboardGuideAction, StoryboardProject, StoryboardTimeline } from "../../../types";
import { worthALook } from "../flow/export/exportCheckLogic";
import { LipSyncGapContext, LipSyncGapHelp, lipSyncGapText } from "../LipSyncGap";
import type { ProjectTabId } from "../projectRoute";
import { modelsMissingReason } from "../storyboardLogic";
import { useProjectEstimate } from "../useProjectEstimate";
import type { UseStoryboardResult } from "../useStoryboard";
import { batchArgs, batchRuns, destinationOf, focusSongSection, opensSongSection, type RailStage } from "./stageLogic";
import { useStageNames } from "./StageRail";
import { useLostPictures } from "../flow/pictures/useLostPictures";
import "./guide.css";
import { useLeadHold } from "../lead/LeadHold";
import { ScoreAction } from "./ScoreAction";

export interface StagePanelProps {
  /** The stage in view. */
  shown: RailStage;
  guide: StoryboardGuide;
  project: StoryboardProject;
  /** The project's timeline: Export's sentence counts the check's own list with it (review m9). */
  timeline?: StoryboardTimeline | null;
  story: Pick<UseStoryboardResult, "busy" | "batch" | "startBatch" | "resumeBatch"> & { reload?: () => Promise<void> };
  onTab: (tab: ProjectTabId) => void;
  /** The tab on screen: a button that would only open it again is not shown. */
  currentTab?: ProjectTabId;
  /** "Step 3 of 8": the step's place among the steps on the bar. */
  position?: { number: number; count: number } | null;
  /** The steps either side, for Back and Next (null at the ends). */
  prev?: { label: string; onClick: () => void } | null;
  next?: { label: string; onClick: () => void } | null;
  /** On a view (the Board, the Editor; review m19): the line names the current step with one button that opens it,
   * and has no Back, Next or the step's own button, which would act from a screen that is not the step. */
  view?: { label: string; onClick: () => void } | null;
  /** The run's card under the line has a button of its own (Carry on, Export): the line has no bright one (ST-24). */
  cardActs?: boolean;
}

export function StagePanel({ shown, guide, project, timeline, story, onTab, currentTab, position, prev, next, view, cardActs = false }: StagePanelProps) {
  const { t } = useTranslation("studio");
  const { names, sentence } = useStageNames();
  const action = shown.stage.action ?? null;
  const destination = action ? destinationOf(action, shown.stage.id) : null;
  const gone = useLostPictures(project);
  // A vocal the film's clips model cannot follow is said here too, not only after each clip has failed (SF-01): its
  // shots are left out, and with no other shot the button is off.
  const gap = useContext(LipSyncGapContext)?.gap;
  const unsung = new Set(gap?.shotIds);
  const wanted = destination?.kind === "batch" ? batchArgs(destination.batch, project, guide, gone) : null;
  const makeable = destination?.kind === "batch" ? batchArgs(destination.batch, project, guide, gone, unsung) : null;
  const batch = makeable ?? wanted;
  const running = story.batch?.state === "queued" || story.batch?.state === "running" || story.batch?.state === "paused";
  // FU-474, as on the run bar: with no model installed for the work, Make stays off and says why.
  // Priced as the batch it starts (m1): Make the pictures names the picture model only, never the clip model.
  const estimate = useProjectEstimate(project.id, project.revision, batch?.shotIds ?? [], batch !== null && batch.what !== "final" && !running,
    batch && batch.what !== "final" ? batch.what : "both", batch?.draft);
  const cannotSing = gap && wanted && !makeable ? lipSyncGapText(gap) : null;
  const missing = batch && !(cannotSing && gap?.pick) ? modelsMissingReason(estimate) : null;  // the gap names the model to get
  const noModel = cannotSing || missing ? [cannotSing, missing].filter(Boolean).join(" ") : null;
  const hold = useLeadHold();

  const buttons: Partial<Record<StoryboardGuideAction, string>> = {
    "attach-song": t("guide.action.attachSong", { defaultValue: "Add the song" }),
    "open-cast": t("guide.action.openCast", { defaultValue: "Open Cast" }),
    "cut-plan": t("guide.action.cutPlan", { defaultValue: "Cut the song into shots" }),
    "plan-shots": t("guide.action.planShots", { defaultValue: "Suggest shots" }),
    "open-storyboard": t("guide.action.openStoryboard", { defaultValue: "Open Pictures" }),
    "open-style": t("flow.action.openStyle", { defaultValue: "Open Style" }),
    "open-shots": t("flow.action.openShots", { defaultValue: "Open Shots" }),
    "make-pictures": t("flow.action.makePictures", { defaultValue: "Make the pictures" }),
    "watch-batch": t("guide.action.watchBatch", { defaultValue: "Watch the progress" }),
    "resume-batch": t("guide.action.resumeBatch", { defaultValue: "Resume" }),
    "retry-failed": t("guide.action.retryFailed", { defaultValue: "Try them again" }),
    "make-drafts": t("guide.action.makeDrafts", { defaultValue: "Make drafts" }),
    "make-missing": t("guide.action.makeMissing", { defaultValue: "Make the missing shots" }),
    "make-final": t("guide.action.makeFinal", { defaultValue: "Make them full size" }),
    "choose-final": t("guide.action.chooseFinal", { defaultValue: "Choose the shots" }),
    "make-clips": t("guide.action.makeClips", { defaultValue: "Make the clips" }),
    "remake-stale": t("guide.action.remakeStale", { defaultValue: "Make them again" }),
    "assign-vocals": t("guide.action.assignVocals", { defaultValue: "Give each shot its vocal" }),
    "make-lipsync": t("guide.action.makeLipsync", { defaultValue: "Make the lip-sync clips" }),
    "open-coverage": t("guide.action.openCoverage", { defaultValue: "See which shots sing" }),
    "open-mixer": t("guide.action.openMixer", { defaultValue: "Open Timeline" }),
    "make-score": t("guide.action.makeScore", { defaultValue: "Make the score" }),
    "open-check": t("guide.action.openCheck", { defaultValue: "Open Export" }),
    export: t("guide.action.export", { defaultValue: "Open Export" }),
  };

  // One run after another: each waits its turn behind the one before (a clip run starts from the pictures made first).
  async function startRuns(runs: ReturnType<typeof batchRuns>) {
    for (const run of runs) await story.startBatch(run.what, run.shotIds, run.force, run.draft);
  }

  function act() {
    if (!destination) return;
    if (destination.kind === "resume") void story.resumeBatch?.();
    else if (destination.kind === "batch" && batch) void startRuns(batchRuns(destination.batch, project, guide, gone, unsung));
    onTab(destination.tab);
    if (action && opensSongSection(action)) focusSongSection();
  }

  // A batch button waits while another batch runs or a change is saving; opening a tab never waits.
  const startsWork = destination?.kind === "batch" || destination?.kind === "resume";
  // With no shot to make, a batch button would do nothing: it is off and says so.
  const nothing = destination?.kind === "batch" && (batch?.shotIds.length ?? 0) === 0
    ? t("guide.action.noShots", { defaultValue: "There are no shots to make yet." })
    : null;
  const disabled = startsWork && (story.busy || (destination?.kind === "batch" && running) || noModel !== null || hold !== null || nothing !== null);
  // Open Export on Export, Open the Storyboard on the Storyboard: nothing to do. A button that scrolls to the Song
  // section still does something on Plan.
  const opensOpenTab = destination?.kind === "tab" && destination.tab === currentTab && !(action && opensSongSection(action));
  // On Pictures and Clips the step's own card has the Make (m14, review M4): the step line keeps its sentence only, so
  // the step has one bright button. A shot with no picture yet is sent to Pictures from the Clips card. A paused run
  // is resumed from its own bar on its step, never from a second Resume here.
  const sameMake = destination?.tab === currentTab
    && ((destination?.kind === "batch" && (action === "make-pictures" || action === "make-clips")) || destination?.kind === "resume");
  // No shot yet, on the tab where a shot is added: the line says that. The stage's own sentence
  // ("Write the shots first.") would send the owner away from the Add shot button under it.
  const addFirst = project.shots.length === 0 && shown.stage.id === "pictures" && currentTab === "pictures";
  // Export before it is made, with nothing that stops it: the sentence counts Export's own check list (review m9).
  const exportShort = shown.stage.short?.code;
  const worth = shown.stage.id === "export" && timeline && shown.stage.status !== "done" && guide.readiness.stops.length === 0
    && exportShort !== "exported" && exportShort !== "exported-part"
    ? worthALook(project, timeline, guide)
    : null;
  const message = addFirst
    ? t("guide.byHand.addShot", { defaultValue: "Add your first shot." })
    : worth === null
      ? sentence(shown.stage)
      : worth > 0
        ? t("flow.export.worthALook", { defaultValue: "{n, plural, one {# point is worth a look before you export.} other {# points are worth a look before you export.}}", n: worth })
        : t("flow.export.nothingStops", { defaultValue: "Nothing stops the export. Export the film." });

  return (
    <div className={`stage-rail__panel stage-rail__panel--${shown.look}`} aria-live="polite">
      <p className="stage-rail__message">
        {view ? (
          <span className="stage-rail__eyebrow">{t("flow.line.current", { defaultValue: "Current step" })}</span>
        ) : position ? (
          <span className="stage-rail__eyebrow">
            {t("flow.line.position", { defaultValue: "Step {n} of {count}", n: position.number, count: position.count })}
          </span>
        ) : null}
        <strong>{names[shown.stage.id]}</strong>
        {" · "}
        {message}
      </p>
      {/* The step's own card says why nothing can be made and how to help it, also when the line's button is another one
          (Try them again, after a failed Make). */}
      {(nothing ?? (destination?.tab === currentTab ? null : noModel)) && !view ? <p className="muted-text stage-rail__note" role="note">{nothing ?? noModel}</p> : null}
      {cannotSing && destination?.tab !== currentTab && !view ? <LipSyncGapHelp /> : null}
      {view ? (
        // A way back to the steps, not the view's own work (the Board's Order, review M4): not the bright button.
        <button type="button" className="secondary-button stage-rail__button stage-rail__open" onClick={view.onClick}>
          {t("flow.line.open", { defaultValue: "Open {step}", step: view.label })}
        </button>
      ) : prev || next ? (
        <span className="stage-rail__nav">
          {prev ? (
            <button type="button" className="secondary-button stage-rail__back" onClick={prev.onClick}>
              {t("flow.line.back", { defaultValue: "Back: {step}", step: prev.label })}
            </button>
          ) : null}
          {next ? (
            // One bright button a step (review M4): Next once the step is done, else the step's own action.
            <button type="button" className={`${shown.stage.status === "done" && !cardActs ? "primary-button" : "secondary-button"} stage-rail__next`} onClick={next.onClick}>
              {t("flow.line.next", { defaultValue: "Next: {step}", step: next.label })}
            </button>
          ) : null}
        </span>
      ) : null}
      {view ? null : action === "make-score" ? (
        <ScoreAction projectId={project.id} revision={project.revision} heldBy={hold ?? (running ? t("guide.score.batch", { defaultValue: "Wait for the shots being made." }) : null)} onMade={() => story.reload?.()} />
      ) : action && !opensOpenTab && !sameMake ? (
        <button type="button" className={`${cardActs ? "secondary-button" : "primary-button"} stage-rail__button`} disabled={disabled} title={(startsWork ? hold : null) ?? noModel ?? undefined} onClick={act}>
          {buttons[action] ?? names[shown.stage.id]}
        </button>
      ) : null}
    </div>
  );
}
