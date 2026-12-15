/**
 * The Overview step's client (studio flow, WP1): "Tidy it up for me" on the brief. The answer is a suggestion only;
 * Use this saves it with the ordinary `set_plan` op, so Undo works.
 */
import { request } from "./storyboard";
import { PLAN_TIMEOUT_MS } from "./storyboardPlan";

export interface StoryboardTidyBrief {
  brief: string;
  model: string;
  seconds: number;
}

export async function tidyStoryboardBrief(projectId: string, brief: string): Promise<StoryboardTidyBrief> {
  return await request("POST", `/api/storyboard/projects/${encodeURIComponent(projectId)}/brief/tidy`, { brief }, PLAN_TIMEOUT_MS);
}
