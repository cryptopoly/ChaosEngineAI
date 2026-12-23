/**
 * Step 1, Overview (studio flow, WP1): on the left "Your film" (name, brief, length, size, shape, frame rate); on the
 * right "What it takes" (every line Measured or Estimated, or one sentence while nothing is known), the film so far and
 * "Models" (writer, pictures, clips, music, effects, voice).
 */
import { FilmCard } from "./overview/FilmCard";
import { FilmSoFar } from "./overview/FilmSoFar";
import { ModelsCard } from "./overview/ModelsCard";
import { useAudioModels } from "./overview/audioModels";
import { filmMusicSeconds, filmSecondsOf, referencesLeft, usePlannedShots } from "./overview/filmPrice";
import { draftClipSize, musicModelReady, timeRows } from "./overview/overviewLogic";
import { TimeTable } from "./overview/TimeTable";
import { useFilmTimes } from "./overview/useFilmTimes";
import type { FlowStepProps } from "./stepProps";
import "./overview/overview.css";

export function OverviewStep({ story, project, timeline, deps, render, onOpenShot, guide, overview }: FlowStepProps) {
  const { ready, onUseSize, onFormat, settingsRequest } = overview;
  const d = project.defaults;
  // Before the shots are written, the planned ones are priced as "Do the rest for me" prices them (ST-20).
  const { planned, loading } = usePlannedShots(project);
  const seconds = filmSecondsOf(project, planned);
  // One rule for the music's length on every screen (`score.score_seconds`), and no price for a model not installed.
  const musicSeconds = filmMusicSeconds(project, planned);
  const audio = useAudioModels();
  const musicReady = musicModelReady(audio?.music ?? null, d.musicModel);
  const wantsMusic = d.musicModel !== "none" && !project.song && musicSeconds !== null && musicReady === true;
  const times = useFilmTimes(project.id, project.revision, project.shots.map((shot) => shot.id), { shots: planned, loading },
    wantsMusic ? { model: d.musicModel ?? null, seconds: musicSeconds } : null);
  const rows = timeRows({
    shots: project.shots.length || (planned?.shots ?? 0),
    seconds: seconds ?? 0,
    pictures: times?.pictures ?? null,
    draftClips: times?.draftClips ?? null,
    fullClips: times?.fullClips ?? null,
    music: project.song ? "song" : d.musicModel === "none" ? "none" : musicReady === false ? "no-model" : times?.music ?? null,
    musicSeconds: musicSeconds ?? 0,
  });

  return (
    <div className="flow-overview">
      <div className="flow-overview__column">
        <FilmCard story={story} project={project} ready={ready} videoFit={deps.videoFit} onUseSize={onUseSize} onFormat={onFormat} />
      </div>
      {/* Models sits on the right (STUDIO-7), so the two columns run about the same length. */}
      <div className="flow-overview__column">
        <TimeTable rows={rows} noLength={!loading && seconds === null} loading={times === null} planned={planned?.shots} referencesLeft={referencesLeft(project)} draftSize={draftClipSize(times?.draftClips ?? null, guide?.quality, d.videoModel)} fullSize={{ width: d.width, height: d.height }} musicModel={d.musicModel ?? null} />
        <FilmSoFar story={story} project={project} timeline={timeline} render={render} onOpenShot={(shotId) => onOpenShot(shotId)} quality={guide?.quality} />
        <ModelsCard story={story} project={project} imageModels={deps.imageModels} videoModels={deps.videoModels} chat={deps.chat ?? {}}
          onOpenAppTab={deps.onOpenAppTab} openRequest={settingsRequest} ready={ready} adviceNotice />
      </div>
    </div>
  );
}
