/**
 * Shot variations: more pictures of a shot, or more clips from one of its pictures, shown grouped by picture so one
 * can be picked (plan: progress/plans/shot-variations.md in the project hub). A variation is an ordinary take; it
 * never becomes the take in use until someone presses "Use this".
 *
 * Contract stubs: the Board and the Shots page import these; the Variations work package fills them in.
 */
import type { StoryboardProject, StoryboardShot, StoryboardSize, StoryboardTake, StoryboardTakeQuality } from "../../../types/storyboard";
import type { UseStoryboardResult } from "../useStoryboard";

export interface ShotVariationsProps {
  projectId: string;
  project: StoryboardProject;
  shot: StoryboardShot;
  /** The shot's number in the film, from 1. */
  number: number;
  story: Pick<UseStoryboardResult, "op" | "startBatch" | "batch" | "batchProgress" | "busy">;
  quality?: Record<string, StoryboardTakeQuality>;
  target?: StoryboardSize | null;
  /** The Board's side column: a compact panel, not a dialog. */
  compact?: boolean;
  /** Open with the count-and-time popover ready for this action. */
  start?: { action: "more-stills" | "more-clips"; takeId?: string };
  onClose?: () => void;
}

/** The Variations panel of one shot. */
export function ShotVariations(_props: ShotVariationsProps): JSX.Element | null {
  return null;
}

export interface VariationsButtonProps {
  shot: StoryboardShot;
  onOpen: () => void;
}

/** "Variations · 5": opens the shot's panel. */
export function VariationsButton(_props: VariationsButtonProps): JSX.Element | null {
  return null;
}

export interface MoreVariationsDialogProps {
  project: StoryboardProject;
  /** The shots to vary (several at once); every unlocked shot the action works on when empty. */
  shotIds: string[];
  story: Pick<UseStoryboardResult, "startBatch" | "batch" | "busy">;
  onClose: () => void;
}

/** "Variations for every shot…": pictures or clips, 1 / 2 / 4, the total time, Start. */
export function MoreVariationsDialog(_props: MoreVariationsDialogProps): JSX.Element | null {
  return null;
}

/** One picture of a shot and the takes whose clips were made from it (same still hash), oldest first. */
export interface TakeGroup {
  /** The take that holds this picture first. */
  picture: StoryboardTake;
  /** Every take with this picture that has a clip, oldest first. */
  clips: StoryboardTake[];
}

/** A shot's takes grouped by picture. */
export function takeGroups(_shot: StoryboardShot): TakeGroup[] {
  return [];
}
