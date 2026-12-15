/** Step 7, Timeline (WP6): the cut, the music made in the project, voice, effects, clip sound and the end title.
 * Today's Mixer tab until WP6 replaces it. */
import { MixerTab } from "../mixer/MixerTab";
import type { FlowStepProps } from "./stepProps";

export function TimelineStep({ story, project, timeline, deps, render, guide, onOpenShot }: FlowStepProps) {
  return (
    <MixerTab story={story} project={project} timeline={timeline} dataDirectory={deps.dataDirectory}
      onOpenShot={(shotId) => onOpenShot(shotId)} render={render} quality={guide?.quality} />
  );
}
