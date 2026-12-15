/** Step 5, Pictures (WP5): one picture per shot, Variations, one pick each, with the references it used. Today's
 * Storyboard tab (the old Drafts) until WP5 replaces it. */
import { StoryboardTab } from "../StoryboardTab";
import type { FlowStepProps } from "./stepProps";

export function PicturesStep({ story, project, timeline, deps, guide, focus }: FlowStepProps) {
  return (
    <StoryboardTab story={story} project={project} timeline={timeline} imageGallery={deps.imageGallery}
      videoGallery={deps.videoGallery} onRefreshGalleries={deps.refreshGalleries} focusShotId={focus.shotId}
      onFocused={focus.onFocused} editRequest={focus.editRequest} onEditRequestHandled={focus.onEditRequestHandled}
      guide={guide} onOpenAppTab={deps.onOpenAppTab} />
  );
}
