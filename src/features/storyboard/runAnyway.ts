import type { StoryboardProject, StoryboardRunAnyway } from "../../types";

/** What a "Run anyway" for the film's own picture or clip model names now: the model, the film's size and, for clips, its
 * longest shot. Null on Automatic, which never picks a model that is too large. */
export function runAnywayFor(project: StoryboardProject | null, kind: "image" | "video"): StoryboardRunAnyway | null {
  const model = project?.defaults[`${kind}Model`];
  if (!project || !model) return null;
  const { width, height } = project.defaults;
  return { kind, model, width, height, seconds: kind === "video" ? Math.max(0, ...project.shots.map((shot) => shot.seconds)) : 0 };
}
