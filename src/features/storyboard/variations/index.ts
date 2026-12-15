/**
 * Shot variations: more pictures of a shot, or more clips from one of its pictures, shown grouped by picture so one
 * can be picked (plan: progress/plans/shot-variations.md in the project hub). A variation is an ordinary take; it
 * never becomes the take in use until someone presses "Use this".
 *
 * The Board and the Shots page import from here.
 */
export { ShotVariations, type ShotVariationsProps } from "./ShotVariations";
export { VariationsButton, type VariationsButtonProps } from "./VariationsButton";
export { MoreVariationsDialog, type MoreVariationsDialogProps } from "./MoreVariationsDialog";
export {
  canMoreClips,
  canMoreStills,
  liveVariations,
  liveVariationText,
  takeGroups,
  type ShotVariationLive,
  type TakeGroup,
  type VariationAction,
} from "./variationsLogic";
