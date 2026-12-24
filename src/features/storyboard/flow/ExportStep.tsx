/** Step 8, Export (WP7): one check list with its fixes, then export. Today's Export tab until WP7 replaces it. */
import { ExportTab } from "../ExportTab";
import { useLeadHold } from "../lead/LeadHold";
import { RunStrip } from "./pictures/parts";
import type { FlowStepProps } from "./stepProps";

export function ExportStep({ story, project, timeline, deps, render, guide, onTab, onOpenShot }: FlowStepProps) {
  const hold = useLeadHold();
  return (
    <div className="export-tab">
      {/* "Make at full size" works while this step is open: its time left, Pause and Stop are here too, not only on Clips. */}
      <RunStrip story={story} hold={hold} />
      <ExportTab story={story} project={project} timeline={timeline} dataDirectory={deps.dataDirectory} onTab={onTab}
        render={render} guide={guide} onOpenShot={(shotId) => onOpenShot(shotId)}
        onOpenUpscaleTab={deps.onOpenAppTab ? () => deps.onOpenAppTab?.("video-upscale") : undefined} />
    </div>
  );
}
