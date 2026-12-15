/**
 * The Overview tab of a project (D-65, D0230): the project lead on the left; on the right the shots at a glance (with
 * the take count of a shot that has variations; a picture shown large has the take footer, whose More pictures and More
 * clips open that shot's Variations panel ready), recent activity and Film setup (open while the project is new, collapsed once it has shots). The next step and the order of the work are the stage
 * rail's (audit change 1, `guide/StageRail.tsx`), which sits above every tab, so this tab no longer keeps its own
 * next-step card or checklist.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject, StoryboardQuality, StoryboardTimeline } from "../../types";
import { useLeadHold } from "./lead/LeadHold";
import { shotItemTakeActions } from "./PlanShotRow";
import type { TFn } from "./qualityText";
import { ShotVariations, type VariationAction } from "./variations";
import { FilmSize } from "./lead/FilmSize";
import { setupShown } from "./lead/leadGate";
import { LeadPanel } from "./lead/LeadPanel";
import type { LeadStatus } from "./lead/leadStatus";
import type { UseLeadResult } from "./lead/useLead";
import type { LeadReady } from "../../api/storyboardLead";
import type { LeadPause } from "./lead/leadPause";
import { OpenLarge } from "./OpenLarge";
import { clipCount, recentActivity, sheetItems, stillOnlyCount, type ActivityLine } from "./overviewLogic";
import { ProjectDefaultsPanel } from "./ProjectDefaultsPanel";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";
import { RoughCutButton } from "./preview/RoughCutButton";
import type { ProjectWorkspaceDeps } from "./ProjectShell";
import type { ProjectTabId } from "./projectRoute";
import { filmSeconds, relativeTime, staleCount, thumbnailOf } from "./storyboardLogic";
import type { UseStoryboardResult } from "./useStoryboard";
import type { UseStoryboardRenderResult } from "./useStoryboardRender";
import "./plan.css";

export interface OverviewTabProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  deps: ProjectWorkspaceDeps;
  render?: UseStoryboardRenderResult;
  onTab: (tab: ProjectTabId) => void;
  onOpenShot: (shotId: string) => void;
  /** Changes when the header asks to open Project defaults. */
  settingsRequest?: number;
  /** `guide.quality`, for the Draft tag in the film player. */
  quality?: StoryboardQuality | null;
  /** The project lead (D0230): its column on the left, the film on the right. */
  lead: UseLeadResult;
  leadStatus: LeadStatus;
  /** The owner works by hand: the lead column says the lead is idle. */
  byHand: boolean;
  onByHand: () => void;
  /** The lead's Start is writing the shot list (kept by the shell). */
  leadWriting: boolean;
  onLeadWriting: (writing: boolean) => void;
  /** The ready check (the shell reads it, for the status line too), and the lead's pause with its fixes. */
  ready: LeadReady | null;
  pause: LeadPause | null;
  onUseSize: (resolution: string) => void;
  /** A change of shape or frame rate (asks first when shots would go out of date). */
  onFormat: (patch: { defaults: Record<string, unknown> }) => void;
  onReload: () => void;
}

export function OverviewTab({ story, project, timeline, deps, render, onTab, onOpenShot, settingsRequest, quality, lead, leadStatus, byHand, onByHand, leadWriting, onLeadWriting, ready, pause, onUseSize, onFormat, onReload }: OverviewTabProps) {
  const { t, i18n } = useTranslation("studio");
  const shots = project.shots;
  const activity = recentActivity(project);
  const activityText = (line: ActivityLine): string => {
    const when = relativeTime(line.at, Date.now(), i18n.language);
    if (line.state === "done" && line.failed === 0)
      return t("overview.activity.done", { defaultValue: "{n, plural, one {Batch of # shot finished} other {Batch of # shots finished}} · {when}", n: line.shots, when });
    if (line.state === "done")
      return t("overview.activity.partly", { defaultValue: "Batch finished, {failed} of {n} shots failed · {when}", failed: line.failed, n: line.shots, when });
    if (line.state === "cancelled") return t("overview.activity.cancelled", { defaultValue: "Batch cancelled · {when}", when });
    if (line.state === "interrupted") return t("overview.activity.interrupted", { defaultValue: "Batch interrupted (the app closed) · {when}", when });
    return t("overview.activity.failed", { defaultValue: "Batch failed · {when}", when });
  };
  const large = sheetItems(project, (n, title) => title || t("board.shot.untitled", { defaultValue: "Shot {n}", n }));
  // The shot whose Variations panel the footer under a picture shown large opened, with the count ready.
  const [variationsOf, setVariationsOf] = useState<{ shotId: string; start: { action: VariationAction; takeId?: string } } | null>(null);
  const hold = useLeadHold();
  const largeActions = shotItemTakeActions(project, story, hold, t as unknown as TFn, (shotId, start) => setVariationsOf({ shotId, start }));
  const variationsIndex = variationsOf ? shots.findIndex((shot) => shot.id === variationsOf.shotId) : -1;
  const variationsShot = variationsIndex >= 0 ? shots[variationsIndex] : null;
  const clips = clipCount(project);
  const stills = stillOnlyCount(project);
  const stale = staleCount(project);
  const cast = project.references.characters.length + project.references.places.length + (project.references.styles?.length ?? 0);

  return (
    <div className="overview-tab overview-tab--lead">
      <LeadPanel project={project} story={story} lead={lead} status={leadStatus} ready={ready} pause={pause} onUseSize={onUseSize} onReload={onReload} chat={deps.chat ?? {}}
        onOpenAppTab={deps.onOpenAppTab} byHand={byHand} onByHand={onByHand} writing={leadWriting} onWriting={onLeadWriting} />
      <div className="overview-tab__film">
      {shots.length > 0 ? (
        <>
          <p className="overview-tab__progress">
            {t("overview.progressClips", {
              defaultValue: "{shots, plural, one {# shot} other {# shots}} · {clips} with a clip · {stills} still only · {stale} stale · {seconds} s",
              shots: shots.length,
              clips,
              stills,
              stale,
              seconds: filmSeconds(timeline),
            })}
            {" · "}
            {t("overview.cast", { defaultValue: "{n, plural, =0 {no cast} one {# in the cast} other {# in the cast}}", n: cast })}
            {" · "}
            {project.audio.length === 0
              ? t("overview.noSound", { defaultValue: "no sound yet" })
              : t("overview.sound", { defaultValue: "{n, plural, one {# sound clip} other {# sound clips}}", n: project.audio.length })}
          </p>
          {/* Once a clip exists the film can be watched at once, without a render (S9). */}
          {clips > 0 ? (
            <div className="overview-tab__actions">
              <RoughCutButton project={project} timeline={timeline} quality={quality} />
            </div>
          ) : null}
          <section className="overview-tab__sheet" aria-label={t("overview.sheet", { defaultValue: "Shots" })}>
            <ul className="contact-sheet" style={{ ["--sheet-ratio" as string]: project.defaults.exportPreset.replace(":", " / ") }}>
              {shots.map((shot, index) => {
                const thumb = thumbnailOf(shot);
                const name = shot.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: index + 1 });
                const inside = (
                  <>
                    {thumb?.kind === "still" ? (
                      <ProjectImage projectId={project.id} rel={thumb.path} version={shot.activeTake} className="contact-sheet__thumb" thumb={256} />
                    ) : thumb ? (
                      <ProjectVideo projectId={project.id} rel={thumb.path} version={shot.activeTake} className="contact-sheet__thumb" />
                    ) : (
                      <span className="contact-sheet__thumb contact-sheet__thumb--empty" aria-hidden="true" />
                    )}
                    <span className="contact-sheet__number">{index + 1}</span>
                    {shot.status === "stale" ? (
                      <span className="badge warning contact-sheet__badge">{t("overview.staleBadge", { defaultValue: "Stale" })}</span>
                    ) : null}
                  </>
                );
                const at = large.findIndex((item) => item.shotId === shot.id);
                // The picture opens large, where a clip plays; going to the shot is the small action under it.
                return (
                  <li key={shot.id} className="contact-sheet__cell">
                    {at >= 0 ? (
                      <OpenLarge projectId={project.id} items={large} start={at} takeActions={largeActions} className={`contact-sheet__item contact-sheet__item--${shot.status}`}
                        label={t("viewer.openShot", { defaultValue: "Open shot {n} large", n: index + 1 })}>
                        {inside}
                      </OpenLarge>
                    ) : (
                      <span className={`contact-sheet__item contact-sheet__item--${shot.status}`} title={name}>{inside}</span>
                    )}
                    {shot.takes.length > 1 ? (
                      <span className="muted-text contact-sheet__takes">
                        {t("board.takes.count", { defaultValue: "{n, plural, one {# take} other {# takes}}", n: shot.takes.length })}
                      </span>
                    ) : null}
                    <button type="button" className="lead-link contact-sheet__go" title={name} onClick={() => onOpenShot(shot.id)}
                      aria-label={t("overview.goToShotLabel", { defaultValue: "Go to shot {n}", n: index + 1 })}>
                      {t("overview.goToShot", { defaultValue: "Go to shot" })}
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        </>
      ) : null}

      {activity.length > 0 || render?.preview || render?.exported ? (
        <section className="overview-tab__activity" aria-labelledby="overview-activity-title">
          <h3 id="overview-activity-title">{t("overview.activity.title", { defaultValue: "Recent activity" })}</h3>
          <ul>
            {render?.exported ? <li>{t("overview.activity.exported", { defaultValue: "Film exported in this session" })}</li> : null}
            {render?.preview ? <li>{t("overview.activity.preview", { defaultValue: "Preview rendered in this session" })}</li> : null}
            {activity.map((line) => (
              <li key={line.id} className={line.state === "done" && line.failed === 0 ? "" : "is-warn"}>{activityText(line)}</li>
            ))}
          </ul>
        </section>
      ) : null}

      {setupShown(lead.lead, leadStatus, lead.messages.length) ? null : (
        <FilmSize project={project} ready={ready} busy={story.busy} onUseSize={onUseSize} />
      )}
      <ProjectDefaultsPanel
        project={project}
        busy={story.busy}
        op={story.op}
        imageModels={deps.imageModels}
        videoModels={deps.videoModels}
        videoFit={deps.videoFit}
        onFormat={onFormat}
        defaultOpen={shots.length === 0 && setupShown(lead.lead, leadStatus, lead.messages.length)}
        openRequest={settingsRequest}
        leadStarted={!setupShown(lead.lead, leadStatus, lead.messages.length)}
        adviceNotice={!setupShown(lead.lead, leadStatus, lead.messages.length)}
      />
      </div>
      {variationsShot && variationsOf ? (
        <ShotVariations
          key={`${variationsShot.id}:${variationsOf.start.action}:${variationsOf.start.takeId ?? ""}`}
          projectId={project.id}
          project={project}
          shot={variationsShot}
          number={variationsIndex + 1}
          story={story}
          quality={story.guide?.quality.takes[variationsShot.id]}
          target={story.guide?.quality.target}
          draftSize={story.guide?.quality.draftSize}
          start={variationsOf.start}
          onClose={() => setVariationsOf(null)}
        />
      ) : null}
    </div>
  );
}
