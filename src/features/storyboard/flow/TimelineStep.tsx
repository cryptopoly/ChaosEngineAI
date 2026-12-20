/** Step 7, Timeline (WP6): the cut on a monitor with its transport, the lanes (clips, their own sound, voice,
 * effects, music and the end title), and under them the music made in the project, voice lines, effects made at the
 * playhead, the clips' own sound and the end title. Built on the mixer (drag, trim, inspector, captions). */
import { useTranslation } from "react-i18next";
import { MixerTab } from "../mixer/MixerTab";
import type { FlowStepProps } from "./stepProps";
import { TimelineCards } from "./timeline/TimelineCards";
import { endTitleSpan } from "./timeline/timelineLogic";

export function TimelineStep({ story, project, timeline, deps, render, guide, onOpenShot, onTab }: FlowStepProps) {
  const { t } = useTranslation("studio");
  return (
    <MixerTab
      story={story}
      project={project}
      timeline={timeline}
      dataDirectory={deps.dataDirectory}
      onOpenShot={(shotId) => (shotId ? onOpenShot(shotId) : onTab("clips"))}
      render={render}
      quality={guide?.quality}
      flow={{
        laneLabels: {
          picture: t("flow.timeline.lane.clips", { defaultValue: "Clips" }),
          native: t("flow.timeline.lane.clipSound", { defaultValue: "Clip sound" }),
        },
        titleLane: {
          label: t("flow.timeline.lane.title", { defaultValue: "Title" }),
          emptyText: t("flow.timeline.lane.noTitle", { defaultValue: "No title." }),
          card: endTitleSpan(project, timeline.total),
        },
        emptyText: t("flow.timeline.empty", { defaultValue: "Nothing to put together yet. Make the clips first." }),
        emptyButtonLabel: t("flow.timeline.openClips", { defaultValue: "Open Clips" }),
        openShotsLabel: t("flow.timeline.openShots", { defaultValue: "Open the shots" }),
        below: (ctx) => <TimelineCards story={story} project={project} ctx={ctx}
          onOpenMusicModels={deps.onOpenAppTab ? (pick) => deps.onOpenAppTab?.("music-models", pick) : undefined}
          onOpenVoiceModels={deps.onOpenAppTab ? () => deps.onOpenAppTab?.("voice-models") : undefined}
          onOpenShots={() => onTab("shots")} />,
      }}
    />
  );
}
