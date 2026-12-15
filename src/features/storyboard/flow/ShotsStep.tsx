/** Step 4, Shots (WP4): the shot list, edited in place, with the length bar, Extend and each shot's cast. Today's
 * Plan tab (with the Song section of a film cut to a song) until WP4 replaces it. */
import { PlanTab } from "../PlanTab";
import type { FlowStepProps } from "./stepProps";

export function ShotsStep({ story, project, deps, onTab, onOpenShot, leadCard }: FlowStepProps) {
  return (
    <PlanTab story={story} project={project} imageGallery={deps.imageGallery} chat={deps.chat ?? {}} onTab={onTab}
      onOpenShot={(shotId, field) => onOpenShot(shotId, field)} leadCard={leadCard} />
  );
}
