/**
 * One open project (D-65): the header with the back link, the one navigation row (D0178, D0230: Overview, the Board,
 * the stages of the stage rail, the Editor; each stage opens its tab: Cast, Plan, Storyboard, Mixer or Export),
 * Project settings, Undo / Redo and the conflict chip, and one line under the row: the project lead's status with
 * Stop while the lead is not idle, else the stage's one next step (audit change 1). The shell owns the project state, so every tab works on this project only, and handles the offline,
 * loading, not-found and error states once for all of them.
 */
import { useEffect, useRef, useState } from "react";
import type { StoryboardStageId } from "../../types";
import { useTranslation } from "react-i18next";
import type { ImageOutputArtifact, VideoOutputArtifact } from "../../types";
import { BoardTab } from "./board/BoardTab";
import { CastTab } from "./CastTab";
import { EditorTab } from "./editor/EditorTab";
import { ExportTab } from "./ExportTab";
import { ConfirmDialog } from "./ConfirmDialog";
import { formatPatch, type VideoFitSource } from "./formatLogic";
import { shotsFormatOutdates } from "./storyboardLogic";
import { MixerTab } from "./mixer/MixerTab";
import { navItemId, navItems, selectedNavItem } from "./guide/navLogic";
import { StagePanel } from "./guide/StagePanel";
import { railStages, shownStage } from "./guide/stageLogic";
import { useGuide } from "./guide/useGuide";
import { AskLeadCard } from "./lead/AskLeadCard";
import { isByHand, markByHand, stageButtonHidden } from "./lead/byHand";
import { leadBefore, leadHold, leadStarted } from "./lead/leadGate";
import { holdReason, LeadHoldNote, LeadHoldProvider } from "./lead/LeadHold";
import { leadPause } from "./lead/leadPause";
import { useLeadReady } from "./lead/useLeadReady";
import { LeadStatusLine } from "./lead/LeadStatusLine";
import { leadStatus } from "./lead/leadStatus";
import { useLead } from "./lead/useLead";
import { OverviewTab } from "./OverviewTab";
import { PlanTab, type PlanChatDeps } from "./PlanTab";
import type { ModelChoice } from "./ProjectDefaultsPanel";
import { isMusicVideo, setProjectName, shownTab, type ProjectTabId } from "./projectRoute";
import { ProjectSettingsPopover } from "./ProjectSettingsPopover";
import { ProjectShellHeader } from "./ProjectShellHeader";
import { StoryboardTab } from "./StoryboardTab";
import { useStoryboard } from "./useStoryboard";
import { useStoryboardRender } from "./useStoryboardRender";
import { UnsavedTextContext } from "./unsavedText";

/** The app tabs a project can send the user to: model pages, Setup (in Settings) and Upscale. */
export type ProjectAppTab = "chat-models" | "image-models" | "video-models" | "music-models" | "video-upscale" | "settings";

/** What the tabs need from the rest of the app. */
export interface ProjectWorkspaceDeps {
  imageGallery: ImageOutputArtifact[];
  videoGallery: VideoOutputArtifact[];
  /** Reads both galleries again (the shot editor's Import footage, when it opens). */
  refreshGalleries?: () => void;
  imageModels: ModelChoice[];
  videoModels: ModelChoice[];
  videoFit?: VideoFitSource;
  /** The app's data directory, to build a path for "Copy path". */
  dataDirectory?: string;
  /** The Plan tab's chat model: what is loaded and how to load one from there (S8). */
  chat?: PlanChatDeps;
  /** Opens another tab of the app (a failed shot's "Open Image Models", the Upscale add-on). */
  /** Open an app page from the film; ``search`` opens Chat Models on that model. */
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
}

/** A shot's editor another tab asks for, and the field to focus in it. */
type FormatPatch = { defaults: Record<string, unknown> };

export interface ShotEditRequest {
  shotId: string;
  field?: "length";
}

export interface ProjectShellProps {
  projectId: string;
  tab: ProjectTabId;
  backendOnline: boolean;
  deps: ProjectWorkspaceDeps;
  onBack: () => void;
  onTab: (tab: ProjectTabId) => void;
}

export type ShellState = "offline" | "notFound" | "error" | "loading" | "ready";

/** What the shell shows instead of (or above) the tabs: handled once here for all seven tabs. */
export function shellState(input: { backendOnline: boolean; notFound: boolean; loaded: boolean; error: string | null }): ShellState {
  if (!input.backendOnline) return "offline";
  if (input.notFound) return "notFound";
  if (input.loaded) return "ready";
  return input.error ? "error" : "loading";
}

/** A remembered project that never loaded here (deleted, or the data folder changed) goes straight back to the list
 * instead of a dead-end card; one that disappears while open keeps the card, so the user sees why it closed. */
export function leaveMissingProject(state: ShellState, everLoaded: boolean): boolean {
  return state === "notFound" && !everLoaded;
}

export function ProjectShell({ projectId, tab: routeTab, backendOnline, deps, onBack, onTab }: ProjectShellProps) {
  const { t } = useTranslation("studio");
  const rawStory = useStoryboard(backendOnline, projectId);
  const { project, timeline } = rawStory;
  const tab = shownTab(project, routeTab);
  const editorProject = Boolean(project?.editor);
  const guide = useGuide(project, backendOnline, rawStory.guide);
  const musicVideo = isMusicVideo(projectId);
  const [focusShotId, setFocusShotId] = useState<string | null>(null);
  // The stage picked on the navigation row: its sentence and button show while its tab is open.
  const [picked, setPicked] = useState<StoryboardStageId | null>(null);
  // Bumped by Project settings' "Change models and voice": Overview opens Project defaults and focuses it.
  const [settingsRequest, setSettingsRequest] = useState(0);
  // One render tracker for the Mixer and Export tabs: the last export, a running render and its clock survive tab switches.
  const rawRender = useStoryboardRender(projectId, backendOnline, () => void rawStory.reload());
  // The project lead (D0230): followed here, so its status line and Stop are on every tab.
  const lead = useLead(projectId, backendOnline && !rawStory.notFound, () => void rawStory.reload());
  const leadState = leadStatus(lead.lead, (project?.shots.length ?? 0) > 0);
  // While the lead works or renders, nothing else heavy starts in this project (D0230): the buttons read the reason
  // and turn themselves off, and a start that slips through does nothing.
  const holdText = holdReason(t, leadHold(leadState));
  const story = holdText ? { ...rawStory, startBatch: async () => false, resumeBatch: async () => false } : rawStory;
  const render = holdText ? { ...rawRender, start: async () => false } : rawRender;
  // The owner chose to make this film by hand: the stage line's own button shows on Overview again.
  const [byHand, setByHand] = useState(() => isByHand(projectId));
  const workByHand = () => {
    markByHand(projectId);
    setByHand(true);
    onTab("storyboard");  // Drafts: where a shot is added by hand
  };
  // Before the lead has a run, the line under the tabs is still the lead's while it writes or offers the shot list.
  const [leadWriting, setLeadWriting] = useState(false);
  const before = project && !editorProject
    ? leadBefore({ status: leadState, started: leadStarted(lead.lead), byHand, writing: leadWriting, proposal: Boolean(project.proposal), onOverview: tab === "overview" })
    : null;
  // The ready check (the models and what fits), read again when the format, a model or the chat model changes.
  const d = project?.defaults;
  const readyKey = d ? `${d.width}x${d.height}@${d.fps}|${d.imageModel}|${d.finalImageModel}|${d.videoModel}|${deps.chat?.loadedChatModel ?? ""}` : "";
  const ready = useLeadReady(projectId, readyKey, Boolean(project) && !editorProject);
  const pause = leadPause(lead.lead?.run ?? null, ready, Boolean(deps.chat?.loadedChatModel));
  const pauseFacts = { size: d?.resolution ?? "720p", minutes: lead.lead?.run?.stallMinutes };
  // A change of size, shape or frame rate puts made shots out of date: asked once, with how many (D0230).
  const [formatAsk, setFormatAsk] = useState<{ patch: FormatPatch; shots: number } | null>(null);
  const changeFormat = (patch: FormatPatch) => {
    const shots = project ? shotsFormatOutdates(project) : 0;
    if (shots > 0) setFormatAsk({ patch, shots });
    else void story.op("edit_project", patch);
  };
  const useSize = (resolution: string) => {
    if (project) changeFormat(formatPatch(project.defaults, { resolution: resolution as never }));
  };
  const reloadChatModel = () => {
    const chat = deps.chat;
    const model = chat?.chatModels?.find((m) => m.key === chat.preferredChatModel) ?? chat?.chatModels?.[0];
    if (model) void chat?.onLoadChatModel?.(model.key);
  };
  const leadCard = <AskLeadCard lead={lead} status={leadState} pause={pause} facts={pauseFacts} onOpenLead={() => onTab("overview")} />;
  const loadedName = project?.name ?? null;
  useEffect(() => {
    if (loadedName) setProjectName(projectId, loadedName);
  }, [projectId, loadedName]);

  // Set by a fix that wants one field of a shot (Lengthen, Shorten): the Storyboard opens that shot's editor on it.
  const [editRequest, setEditRequest] = useState<ShotEditRequest | null>(null);

  const openShot = (shotId: string | null, field?: "length") => {
    if (shotId && field) {
      setEditRequest({ shotId, field });
      setFocusShotId(null);
    } else {
      setFocusShotId(shotId);
    }
    onTab("storyboard");
  };

  const state = shellState({ backendOnline, notFound: story.notFound, loaded: Boolean(project && timeline), error: story.error });
  const everLoaded = useRef(false);
  if (state === "ready") everLoaded.current = true;
  const leave = leaveMissingProject(state, everLoaded.current);
  useEffect(() => {
    if (leave) onBack();
  }, [leave, onBack]);
  const rail = state === "ready" && project && guide && !editorProject ? railStages(guide.stages, { musicVideo }) : null;
  const items = navItems(rail, editorProject);
  const selected = selectedNavItem(items, tab, picked);
  const shown = rail ? shownStage(rail, selected?.kind === "stage" ? selected.rail.stage.id : null) : null;
  let body: React.ReactNode;
  if (state === "offline") {
    body = <p className="muted-text">{t("storyboard.offline", { defaultValue: "Waiting for the backend…" })}</p>;
  } else if (state === "notFound") {
    body = (
      <div className="empty-state">
        <p className="muted-text">{t("projectShell.notFound", { defaultValue: "This project is not there any more." })}</p>
        <button type="button" className="primary-button" onClick={onBack}>
          {t("projectShell.backToList", { defaultValue: "Back to projects" })}
        </button>
      </div>
    );
  } else if (!project || !timeline) {
    body = state === "error" ? (
      <div className="callout error" role="alert">
        <p>{story.error}</p>
        <button type="button" className="secondary-button" onClick={() => void story.reload()}>
          {t("board.reload", { defaultValue: "Reload" })}
        </button>
      </div>
    ) : (
      <p className="muted-text" role="status">{t("board.loading", { defaultValue: "Loading the project…" })}</p>
    );
  } else {
    body = (
      <>
        {story.error ? (
          <div className="callout error" role="alert">
            <p>{story.error}</p>
          </div>
        ) : null}
        {tab === "overview" ? <OverviewTab story={story} project={project} timeline={timeline} deps={deps} render={render} onTab={onTab} onOpenShot={openShot} settingsRequest={settingsRequest} quality={guide?.quality} lead={lead} leadStatus={leadState} byHand={byHand} onByHand={workByHand} leadWriting={leadWriting} onLeadWriting={setLeadWriting} ready={ready} pause={pause} onUseSize={useSize} onFormat={changeFormat} onReload={reloadChatModel} /> : null}
        {tab === "plan" ? <PlanTab story={story} project={project} imageGallery={deps.imageGallery} chat={deps.chat ?? {}} onTab={onTab} onOpenShot={openShot} leadCard={leadCard} /> : null}
        {tab === "cast" ? <CastTab story={story} project={project} imageGallery={deps.imageGallery} /> : null}
        {tab === "storyboard" ? (
          <StoryboardTab
            story={story}
            project={project}
            timeline={timeline}
            imageGallery={deps.imageGallery}
            videoGallery={deps.videoGallery}
            onRefreshGalleries={deps.refreshGalleries}
            focusShotId={focusShotId}
            onFocused={() => setFocusShotId(null)}
            editRequest={editRequest}
            onEditRequestHandled={() => setEditRequest(null)}
            guide={guide}
            onOpenAppTab={deps.onOpenAppTab}
          />
        ) : null}
        {tab === "editor" ? (
          <EditorTab story={story} project={project} timeline={timeline} render={render} dataDirectory={deps.dataDirectory} onTab={onTab} />
        ) : null}
        {tab === "freestyle" ? <BoardTab story={story} project={project} chat={deps.chat ?? {}} onTab={onTab} leadCard={leadCard} /> : null}
        {tab === "mixer" ? (
          <MixerTab story={story} project={project} timeline={timeline} dataDirectory={deps.dataDirectory} onOpenShot={openShot} render={render} quality={guide?.quality} />
        ) : null}
        {tab === "export" ? (
          <ExportTab
            story={story}
            project={project}
            timeline={timeline}
            dataDirectory={deps.dataDirectory}
            onTab={onTab}
            render={render}
            guide={guide}
            onOpenShot={openShot}
            onOpenUpscaleTab={deps.onOpenAppTab ? () => deps.onOpenAppTab?.("video-upscale") : undefined}
          />
        ) : null}
      </>
    );
  }

  return (
    <UnsavedTextContext.Provider value={story.unsaved ?? null}>
      <LeadHoldProvider value={holdText}>
      <div className="content-grid storyboard-page">
        <section className="panel span-2 project-shell">
          <ProjectShellHeader
            project={project}
            busy={story.busy}
            conflict={story.notice === "conflict"}
            onDismissConflict={story.dismissNotice}
            onBack={onBack}
            onUndo={() => void story.undo()}
            onRedo={() => void story.redo()}
            nav={{
              items,
              selected,
              onSelect: (item) => {
                setPicked(item.kind === "stage" ? item.rail.stage.id : null);
                onTab(item.tab);
              },
            }}
            settings={
              project ? (
                <ProjectSettingsPopover
                  project={project}
                  busy={story.busy}
                  onRename={(name) => story.op("edit_project", { name })}
                  onOpenSettings={() => {
                    setSettingsRequest((n) => n + 1);
                    onTab("overview");
                  }}
                  imageModels={deps.imageModels}
                  videoModels={deps.videoModels}
                />
              ) : null
            }
            stagePanel={
              // One voice for the next step: the lead's while it is at work (also before its first run, while it
              // writes or offers the shot list), else the stage's own sentence, for an owner who works by hand.
              project && !editorProject && (before || (leadState.state !== "idle" && leadState.state !== "setup")) ? (
                <LeadStatusLine status={leadState} before={before} run={lead.lead?.run ?? null} pause={pause} facts={pauseFacts} busy={lead.busy || story.busy}
                  onOverview={tab === "overview"} onStop={() => void lead.stop()} onOpenLead={() => onTab("overview")}
                  onExport={() => onTab("export")} onUseSize={useSize} onReload={reloadChatModel} />
              ) : shown && project && guide ? (
                <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={onTab} currentTab={tab}
                  noButton={stageButtonHidden({ onOverview: tab === "overview", leadStarted: leadStarted(lead.lead), byHand, paused: shown.stage.action === "resume-batch" })} byHand={byHand} />
              ) : null
            }
          />
          <div className="project-shell__panel" role="tabpanel" id={`project-panel-${tab}`} aria-labelledby={selected ? navItemId(selected) : undefined}>
            {tab === "overview" || !project ? null : <LeadHoldNote />}
            {body}
          </div>
        </section>
      </div>
      {formatAsk ? (
        <ConfirmDialog
          title={t("format.ask.title", { defaultValue: "Change the film's format?" })}
          body={t("format.ask.body", {
            defaultValue: "{n, plural, one {# shot is already made. It is marked out of date and keeps its picture and clip until you make it again.} other {# shots are already made. They are marked out of date and keep their pictures and clips until you make them again.}}",
            n: formatAsk.shots,
          })}
          confirmLabel={t("format.ask.confirm", { defaultValue: "Change it" })}
          onConfirm={() => {
            void story.op("edit_project", formatAsk.patch);
            setFormatAsk(null);
          }}
          onCancel={() => setFormatAsk(null)}
        />
      ) : null}
      </LeadHoldProvider>
    </UnsavedTextContext.Provider>
  );
}
