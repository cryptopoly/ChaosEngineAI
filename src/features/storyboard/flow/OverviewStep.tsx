/** Step 1, Overview (WP1): the brief, the film's length, size and shape, every model, and what it takes. Today's
 * Overview tab until WP1 replaces it. */
import { OverviewTab } from "../OverviewTab";
import type { FlowStepProps } from "./stepProps";

export function OverviewStep({ story, project, timeline, deps, render, onTab, onOpenShot, guide, overview }: FlowStepProps) {
  return (
    <OverviewTab story={story} project={project} timeline={timeline} deps={deps} render={render} onTab={onTab}
      onOpenShot={onOpenShot} quality={guide?.quality} {...overview} />
  );
}
