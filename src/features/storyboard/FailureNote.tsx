/**
 * A failed picture or clip on its row: the plain reason, the button that helps and the technical text folded away. The
 * backend's action code (`storyboard/failure.py`) picks the button; "Try again" stands beside it where the app cannot
 * see that the cause was put right.
 */
import { useContext, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardEstimate } from "../../api/storyboard";
import { CloseIcon } from "../../components/icons/ActionIcons";
import type { StoryboardBatchRecord, StoryboardFailure, StoryboardProject, StoryboardShot } from "../../types";
import { requestSettingsSection } from "../settings/settingsSection";
import { useVideoTools } from "../videotools/useVideoTools";
import { VideoToolsPrompt } from "../videotools/VideoToolsPrompt";
import { failureSentence } from "./failureText";
import { clipSizeOfTake } from "./flow/pictures/makingLogic";
import { keptWith } from "./flow/shots/checksLogic";
import { LipSyncGapContext, LipSyncGapHelp } from "./LipSyncGap";
import type { ProjectAppTab } from "./ProjectShell";
import type { TFn } from "./qualityText";
import { activeTakeOf } from "./storyboardLogic";
import type { UseStoryboardResult } from "./useStoryboard";
import { OpenFilmSettings, WaitingModelHelp } from "./WaitingModelHelp";

export type FailureWay = "draft" | "overview" | "models" | "waiting" | "lipSync" | "videoTools" | "words" | "disk" | "retry";

/** The one thing that helps now. `atFull`: a clip that was made at full size. `smaller`: only a draft of it was made here
 * before. `waiting`, `noModel`: what the step's next make still lacks; with neither, the model or engine came since, and
 * trying again is right. */
export function failureWay(
  failure: Pick<StoryboardFailure, "code" | "action" | "older">,
  now: { atFull: boolean; smaller?: boolean; waiting: boolean; noModel: boolean; lipSync: boolean },
): FailureWay {
  switch (failure.action) {
    case "smaller-size":
      if (now.smaller) return "overview";  // the shot has its draft
      if (failure.older && failure.code === "out-of-memory") return "retry";  // that size was made here before
      return now.atFull ? "draft" : "overview";
    case "open-models":
      if (failure.code === "lipsync-model") return now.lipSync ? "lipSync" : "retry";
      if (failure.code === "references-unsupported" || failure.code === "needs-nvidia") return "overview";
      if (failure.code === "download-blocked") return "models";
      return now.waiting ? "waiting" : now.noModel ? "models" : "retry";
    case "install-video-tools": return "videoTools";
    case "edit-shot": return "words";
    case "free-disk": return "disk";
    default: return "retry";
  }
}

/** The run that failed, once more as it was asked for: one more picture or clip (from the same take's picture), the clip
 * again, or the shot's own. */
export function failedRun(batch: StoryboardBatchRecord | undefined, failure: Pick<StoryboardFailure, "kind">, draft: boolean, takeId?: string | null) {
  const what = failure.kind === "still" ? "still" as const : "clip" as const;
  switch (batch?.what) {
    case "more-stills":
    case "more-clips":
      return { what: batch.what, draft: failure.kind === "clip" && draft, extra: { count: 1 as const, ...(takeId ? { takeId } : {}) } };
    case "redo-still":
    case "redo-clip":
      return { what: batch.what, draft: false };
    default:
      return { what, draft: failure.kind === "clip" && draft };
  }
}

export interface FailureNoteProps {
  failure: StoryboardFailure;
  story: UseStoryboardResult;
  project: StoryboardProject;
  shot: StoryboardShot;
  /** What the step's next make lacks (`waiting`), and that it lacks a model. */
  estimate?: StoryboardEstimate | null;
  noModel: boolean;
  /** Why making is off, or null. */
  off: string | null;
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
  /** The shot's words, on Shots. */
  onWords: () => void;
}

function InstallVideoTools({ retry }: { retry: ReactNode }) {
  const tools = useVideoTools(true);
  if (tools.status?.installed) return <>{retry}</>;
  return (
    <VideoToolsPrompt status={tools.status} busy={tools.busy} percent={tools.percent} error={tools.error}
      onInstall={() => void tools.install()} onChooseFile={(path) => void tools.chooseFile(path)} onDismissError={tools.clearError} />
  );
}

export function FailureNote({ failure, story, project, shot, estimate, noModel, off: makeOff, onOpenAppTab, onWords }: FailureNoteProps) {
  const { t } = useTranslation("studio");
  const off = makeOff ?? (shot.locked ? t("flow.make.whyLocked", { defaultValue: "The shot is locked" }) : null);
  const openFilmSettings = useContext(OpenFilmSettings);
  const lipSync = useContext(LipSyncGapContext);
  const picture = failure.kind === "still";
  const batch = project.batches?.find((record) => record.id === failure.batchId);
  const result = batch?.results.find((step) => step.shotId === shot.id && step.kind === failure.kind && step.state === "failed");
  const draft = !picture && (result?.draft ?? (batch?.what === "clip" ? Boolean(batch.draft) : shot.clipSize === "draft"));
  const waiting = estimate?.waiting?.[picture ? "image" : "video"];
  const atFull = !picture && !draft;
  const [older, quality] = [failure.older ? activeTakeOf(shot) : null, story.guide?.quality];
  const smaller = atFull && older !== null && clipSizeOfTake(older, quality?.takes?.[shot.id]?.[older.id], quality) === "draft";
  const way = failureWay(failure, { atFull, smaller, waiting: Boolean(waiting), noModel, lipSync: Boolean(lipSync?.gap.shotIds.includes(shot.id)) });
  const run = (atDraft: boolean) => {
    const again = failedRun(batch, failure, atDraft, result?.fromTake);
    void story.startBatch(again.what, [shot.id], false, again.draft, again.extra);
  };
  const button = (label: string, onClick: () => void, reason: string | null = null) => (
    <button type="button" className="secondary-button" disabled={reason !== null} title={reason ?? undefined} onClick={onClick}>{label}</button>
  );
  const retry = button(t("flow.clips.row.retry", { defaultValue: "Try again" }), () => run(draft), off);
  let help: ReactNode;
  switch (way) {
    case "draft":
      help = button(t("board.failureHelp.draft", { defaultValue: "Make it at draft size" }), () => {
        void story.op("set_clip_size", { size: "draft", shotIds: [shot.id] }).then((ok) => { if (ok) run(true); });
      }, off);
      break;
    case "overview":
      help = <>{openFilmSettings ? button(t("flow.shots.toOverview", { defaultValue: "Go to Overview" }), openFilmSettings) : null}{retry}</>;
      break;
    case "models":
      help = <>{onOpenAppTab ? button(picture
        ? t("board.failure.actionImageModels", { defaultValue: "Open Image Models" })
        : t("board.failure.actionVideoModels", { defaultValue: "Open Video Models" }), () => onOpenAppTab(picture ? "image-models" : "video-models")) : null}{off ? null : retry}</>;
      break;
    case "waiting":
      help = <WaitingModelHelp model={waiting!} kind={picture ? "image" : "video"} onOpenAppTab={onOpenAppTab} />;
      break;
    case "lipSync":
      help = <LipSyncGapHelp />;
      break;
    case "videoTools":
      help = <InstallVideoTools retry={retry} />;
      break;
    case "words":
      help = button(t("flow.pictures.writeWords", { defaultValue: "Write the words" }), onWords);
      break;
    case "disk":
      help = <>{onOpenAppTab ? button(t("board.failureHelp.disk", { defaultValue: "See what takes up space" }), () => {
        requestSettingsSection("disk");
        onOpenAppTab("settings");
      }) : null}{retry}</>;
      break;
    default:
      help = retry;
  }
  return (
    <div className="callout warning failure-note" role="note" data-testid="failure-note" data-way={way}>
      <div className="failure-note__line">
        <span>
          {failure.older ? `${picture
            ? t("board.failureHelp.olderPicture", { defaultValue: "The new picture was not made; the one in the film stays." })
            : t("board.failureHelp.olderClip", { defaultValue: "The new clip was not made; the one in the film stays." })} ` : ""}
          {failureSentence(t as unknown as TFn, failure)}
        </span>
        {help}
        {failure.key ? (
          <button type="button" className="icon-button failure-note__dismiss" aria-label={t("storyboard.dismiss", { defaultValue: "Dismiss" })}
            onClick={() => void story.op("set_flow", { checksKept: keptWith(project, failure.key!) })}>
            <CloseIcon aria-hidden="true" />
          </button>
        ) : null}
      </div>
      {failure.error ? (
        <details className="debug-details">
          <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
          <pre>{failure.error}</pre>
        </details>
      ) : null}
    </div>
  );
}
