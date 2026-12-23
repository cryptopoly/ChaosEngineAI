/**
 * The cards under the Timeline step's lanes: picture and sound together (clip sound, end title), the music made in
 * the project, voice lines and effects. They read the film's music once per project revision, and change the project
 * through ops (models, clip sound, end title) or through the music routes (takes, pick, effects), then reload it.
 */
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../../../types";
import { useLeadHold } from "../../lead/LeadHold";
import { clipSoundPatches } from "../../mixer/clipSound";
import type { MixerFlowContext } from "../../mixer/MixerTab";
import type { UseStoryboardResult } from "../../useStoryboard";
import { failureOf } from "../../usePlan";
import { EffectsCard } from "./EffectsCard";
import { MusicCard } from "./MusicCard";
import { PictureSoundCard } from "./PictureSoundCard";
import { getScoreInfo, type ScoreInfo } from "./timelineApi";
import { SpokenLinesCard } from "../../voices/SpokenLinesCard";
import { SoundLayersCard } from "../../sound/SoundLayersCard";
import { isWriterPick } from "../rest/restLogic";
import "./timeline.css";

export interface TimelineCardsProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  ctx: MixerFlowContext;
  /** Opens Music > Models from the Music card when no music model can run. */
  /** Opens Music Models; `pick` is the film's music model, which that page then offers first. */
  onOpenMusicModels?: (pick?: string) => void;
  /** Opens Voice > Models from the Voice card when no voice is ready. */
  onOpenVoiceModels?: () => void;
  /** Opens the Shots step from the Voice card when lines run late. */
  onOpenShots?: () => void;
}

/** Opens a site in the browser (the ACE Music licence line). */
function openUrl(url: string) {
  void import("@tauri-apps/plugin-opener")
    .then(({ openUrl: open }) => open(url))
    .catch(() => window.open(url, "_blank", "noopener"));
}

export function TimelineCards({ story, project, ctx, onOpenMusicModels, onOpenVoiceModels, onOpenShots }: TimelineCardsProps) {
  const { t } = useTranslation("studio");
  const [info, setInfo] = useState<ScoreInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const hold = useLeadHold();
  const running = story.batch?.state === "queued" || story.batch?.state === "running";
  const heldBy = hold ?? (running ? t("flow.timeline.heldByBatch", { defaultValue: "Wait for the shots being made." }) : null);

  const readInfo = useCallback(async () => {
    try {
      setInfo(await getScoreInfo(project.id));
      setInfoError(null);
    } catch (err) {
      setInfoError(failureOf(err).message);
    }
  }, [project.id]);

  useEffect(() => {
    void readInfo();
  }, [readInfo, project.revision]);

  const changed = useCallback(async () => {
    await story.reload();
    await readInfo();
  }, [story, readInfo]);

  return (
    <div className="flow-timeline__cards">
      <PictureSoundCard
        story={story}
        project={project}
        disabled={ctx.disabled}
        onClipSound={(on) => {
          for (const patch of clipSoundPatches(project.shots, on)) void story.opFrom("edit_shot", () => patch);
        }}
        onEndTitle={(change) => void story.op("edit_project", { export: change })}
      />
      <MusicCard
        projectId={project.id}
        revision={project.revision}
        info={info}
        infoError={infoError}
        heldBy={heldBy}
        disabled={ctx.disabled}
        writerPick={project.audio.some((clip) => clip.kind === "music" && isWriterPick(project, clip.id))}
        onChooseModel={(choice) => void story.op("edit_project", { defaults: { musicModel: choice } })}
        onChanged={changed}
        onOpenUrl={openUrl}
        onOpenModels={onOpenMusicModels}
      />
      <SpokenLinesCard story={story} project={project} disabled={ctx.disabled || heldBy !== null}
        playheadS={ctx.playheadS} addDisabled={ctx.disabled} onAdd={() => ctx.openAdd("voice")} onOpenModels={onOpenVoiceModels}
        onOpenShots={onOpenShots} />
      <SoundLayersCard story={story} project={project} disabled={ctx.disabled || heldBy !== null}
        onOpenModels={onOpenMusicModels ? () => onOpenMusicModels() : undefined} />
      <EffectsCard
        projectId={project.id}
        revision={project.revision}
        playheadS={ctx.playheadS}
        heldBy={heldBy}
        disabled={ctx.disabled}
        onChooseModel={(choice) => void story.op("edit_project", { defaults: { soundModel: choice } })}
        onChanged={changed}
        onOpenModels={onOpenMusicModels ? () => onOpenMusicModels() : undefined}
      />
    </div>
  );
}
