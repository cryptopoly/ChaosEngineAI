/**
 * Step 1, Overview (studio flow, WP1): on the left "Your film" (name, brief, length, size, shape, frame rate) and
 * "Models" (writer, pictures, clips, music, effects, voice); on the right "What it takes" (every line Measured or
 * Estimated), the project lead with its ready rows and their fixes, and the film so far.
 */
import { setupShown } from "../lead/leadGate";
import { LeadPanel } from "../lead/LeadPanel";
import { planOf } from "../planLogic";
import { FilmCard } from "./overview/FilmCard";
import { FilmSoFar } from "./overview/FilmSoFar";
import { ModelsCard } from "./overview/ModelsCard";
import { useAudioModels } from "./overview/audioModels";
import { musicModelReady, musicSecondsFor, timeRows } from "./overview/overviewLogic";
import { TimeTable } from "./overview/TimeTable";
import { useFilmTimes } from "./overview/useFilmTimes";
import type { FlowStepProps } from "./stepProps";
import "./overview/overview.css";

export function OverviewStep({ story, project, timeline, deps, render, onOpenShot, guide, overview }: FlowStepProps) {
  const { lead, leadStatus, byHand, onByHand, leadWriting, onLeadWriting, ready, pause, onUseSize, onFormat, onReload, settingsRequest } = overview;
  const d = project.defaults;
  const asked = planOf(project).filmSeconds ?? 0;
  const seconds = project.shots.length ? project.shots.reduce((sum, shot) => sum + shot.seconds, 0) : asked;
  // One rule for the music's length on every screen (`score.score_seconds`), and no price for a model not installed.
  const musicSeconds = musicSecondsFor(project.shots.map((shot) => shot.seconds), asked);
  const audio = useAudioModels();
  const musicReady = musicModelReady(audio?.music ?? null, d.musicModel);
  const wantsMusic = d.musicModel !== "none" && seconds > 0 && musicReady === true;
  const times = useFilmTimes(project.id, project.revision, project.shots.map((shot) => shot.id),
    wantsMusic ? { model: d.musicModel ?? null, seconds: musicSeconds } : null);
  const rows = timeRows({
    shots: project.shots.length,
    seconds,
    pictures: times.pictures,
    draftClips: times.draftClips,
    fullClips: times.fullClips,
    music: d.musicModel === "none" ? "none" : musicReady === false ? "no-model" : times.music != null ? { seconds: times.music } : null,
    musicSeconds,
  });

  return (
    <div className="flow-overview">
      <div className="flow-overview__column">
        <FilmCard story={story} project={project} ready={ready} videoFit={deps.videoFit} onUseSize={onUseSize} onFormat={onFormat} />
        <ModelsCard story={story} project={project} imageModels={deps.imageModels} videoModels={deps.videoModels} chat={deps.chat ?? {}}
          onOpenAppTab={deps.onOpenAppTab} openRequest={settingsRequest}
          adviceNotice={!setupShown(lead.lead, leadStatus, lead.messages.length)} />
      </div>
      <div className="flow-overview__column">
        <TimeTable rows={rows} draftSize={guide?.quality.draftSize ?? null} fullSize={{ width: d.width, height: d.height }} musicModel={d.musicModel ?? null} />
        <LeadPanel project={project} story={story} lead={lead} status={leadStatus} ready={ready} pause={pause} onUseSize={onUseSize} onReload={onReload}
          chat={deps.chat ?? {}} onOpenAppTab={deps.onOpenAppTab} byHand={byHand} onByHand={onByHand} writing={leadWriting} onWriting={onLeadWriting} />
        <FilmSoFar story={story} project={project} timeline={timeline} render={render} onOpenShot={(shotId) => onOpenShot(shotId)} quality={guide?.quality} />
      </div>
    </div>
  );
}
