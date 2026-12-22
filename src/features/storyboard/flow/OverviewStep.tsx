/**
 * Step 1, Overview (studio flow, WP1): on the left "Your film" (name, brief, length, size, shape, frame rate); on the
 * right "What it takes" (every line Measured or Estimated, or one sentence while nothing is known), the film so far and
 * "Models" (writer, pictures, clips, music, effects, voice).
 */
import { useEffect, useState } from "react";
import { getStoryboardShotTemplates } from "../../../api/storyboardPlan";
import { planOf } from "../planLogic";
import { FilmCard } from "./overview/FilmCard";
import { FilmSoFar } from "./overview/FilmSoFar";
import { ModelsCard } from "./overview/ModelsCard";
import { useAudioModels } from "./overview/audioModels";
import { draftClipSize, musicModelReady, musicSecondsFor, timeRows } from "./overview/overviewLogic";
import { TimeTable } from "./overview/TimeTable";
import { useFilmTimes } from "./overview/useFilmTimes";
import type { FlowStepProps } from "./stepProps";
import "./overview/overview.css";

export function OverviewStep({ story, project, timeline, deps, render, onOpenShot, guide, overview }: FlowStepProps) {
  const { ready, onUseSize, onFormat, settingsRequest } = overview;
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
  // Before the shots are written, the shot list template's count stands in for them (polish review n16).
  const [plannedShots, setPlannedShots] = useState(0);
  const unwritten = project.shots.length === 0;
  useEffect(() => {
    if (!unwritten) return;
    let live = true;
    getStoryboardShotTemplates(project.id)
      .then((info) => live && setPlannedShots(info.slots.length))
      .catch(() => live && setPlannedShots(0));
    return () => {
      live = false;
    };
  }, [project.id, project.revision, unwritten]);
  const rows = timeRows({
    shots: project.shots.length,
    seconds,
    pictures: times.pictures,
    draftClips: times.draftClips,
    fullClips: times.fullClips,
    music: d.musicModel === "none" ? "none" : musicReady === false ? "no-model" : times.music != null ? { seconds: times.music } : null,
    musicSeconds,
    plannedShots: unwritten ? plannedShots : 0,
  });

  return (
    <div className="flow-overview">
      <div className="flow-overview__column">
        <FilmCard story={story} project={project} ready={ready} videoFit={deps.videoFit} onUseSize={onUseSize} onFormat={onFormat} />
      </div>
      {/* Models sits on the right (STUDIO-7), so the two columns run about the same length. */}
      <div className="flow-overview__column">
        <TimeTable rows={rows} noLength={unwritten && !asked} draftSize={draftClipSize(times.draftClips, guide?.quality)} fullSize={{ width: d.width, height: d.height }} musicModel={d.musicModel ?? null} />
        <FilmSoFar story={story} project={project} timeline={timeline} render={render} onOpenShot={(shotId) => onOpenShot(shotId)} quality={guide?.quality} />
        <ModelsCard story={story} project={project} imageModels={deps.imageModels} videoModels={deps.videoModels} chat={deps.chat ?? {}}
          onOpenAppTab={deps.onOpenAppTab} openRequest={settingsRequest} ready={ready} adviceNotice />
      </div>
    </div>
  );
}
