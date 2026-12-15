/** Step 6, Clips (WP5): a clip from each picked picture, Variations, one pick each, Draft or Full size per shot.
 * Today's Storyboard tab (the old Final) until WP5 replaces it. */
import { StoryboardTab } from "../StoryboardTab";
import type { FlowStepProps } from "./stepProps";

export function ClipsStep({ story, project, timeline, deps, guide, focus }: FlowStepProps) {
  return (
    <StoryboardTab story={story} project={project} timeline={timeline} imageGallery={deps.imageGallery}
      videoGallery={deps.videoGallery} onRefreshGalleries={deps.refreshGalleries} focusShotId={focus.shotId}
      onFocused={focus.onFocused} editRequest={focus.editRequest} onEditRequestHandled={focus.onEditRequestHandled}
      guide={guide} onOpenAppTab={deps.onOpenAppTab} />
  );
}
