/** Step 2, Style (WP3): make style pictures from the style words, pick the one the film follows. Today's style
 * section of the Cast tab until WP3 replaces it. */
import { CastTab } from "../CastTab";
import type { FlowStepProps } from "./stepProps";

export function StyleStep({ story, project, deps }: FlowStepProps) {
  return <CastTab story={story} project={project} imageGallery={deps.imageGallery} kinds={["style"]} />;
}
