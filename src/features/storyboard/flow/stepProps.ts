/**
 * What the project shell gives every step of the flow (schema 4). One bag for all eight steps, so a step's screen
 * (`flow/<Step>Step.tsx`) can use anything the shell has without the shell changing for it. Shared by every work
 * package: add a field here only when a step needs something the shell does not give yet, and say so
 * (`studio-flow-contract.md`, "Shared files").
 */
import type { ReactNode } from "react";
import type { StoryboardGuide, StoryboardProject, StoryboardTimeline } from "../../../types";
import type { OverviewExtras } from "./overview/extras";
import type { ProjectWorkspaceDeps, ShotEditRequest } from "../ProjectShell";
import type { ProjectTabId } from "../projectRoute";
import type { UseStoryboardResult } from "../useStoryboard";
import type { UseStoryboardRenderResult } from "../useStoryboardRender";

export type { OverviewExtras } from "./overview/extras";

export interface FlowStepProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  /** The guide block (steps, quality, coverage, failures, readiness, cast); null while it loads. */
  guide: StoryboardGuide | null;
  deps: ProjectWorkspaceDeps;
  /** The shell's render tracker, shared by Timeline and Export. */
  render: UseStoryboardRenderResult;
  /** Open another step or view. */
  onTab: (tab: ProjectTabId) => void;
  /** Open a shot (its editor on Pictures, on its length when asked; on Shots with its words focused for "words"). */
  onOpenShot: (shotId: string | null, field?: "length" | "words") => void;
  /** A shot to bring into view on arrival, and one whose editor another step asked for. */
  focus: {
    shotId: string | null;
    onFocused: () => void;
    editRequest: ShotEditRequest | null;
    onEditRequestHandled: () => void;
  };
  /** The small Project lead card, for the steps that show it. */
  leadCard: ReactNode;
  overview: OverviewExtras;
}
