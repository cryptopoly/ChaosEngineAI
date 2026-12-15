/** Step 8, Export (WP7): one check list with its fixes, then export. Today's Export tab until WP7 replaces it. */
import { ExportTab } from "../ExportTab";
import type { FlowStepProps } from "./stepProps";

export function ExportStep({ story, project, timeline, deps, render, guide, onTab, onOpenShot }: FlowStepProps) {
  return (
    <ExportTab story={story} project={project} timeline={timeline} dataDirectory={deps.dataDirectory} onTab={onTab}
      render={render} guide={guide} onOpenShot={(shotId) => onOpenShot(shotId)}
      onOpenUpscaleTab={deps.onOpenAppTab ? () => deps.onOpenAppTab?.("video-upscale") : undefined} />
  );
}
