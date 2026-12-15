/** Step 3, Cast (WP3): the characters (and places), one picked picture each, made with the style picture. Today's
 * Cast tab without its style section until WP3 replaces it. */
import { CastTab } from "../CastTab";
import type { FlowStepProps } from "./stepProps";

export function CastStep({ story, project, deps }: FlowStepProps) {
  return <CastTab story={story} project={project} imageGallery={deps.imageGallery} kinds={["character", "place"]} />;
}
