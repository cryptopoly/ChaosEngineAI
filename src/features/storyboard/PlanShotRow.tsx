/** What the footer under a shot's take shown large can do (Use this, More clips, More pictures, Discard). */
import type { StoryboardProject, StoryboardShot } from "../../types";
import type { ViewerItem, ViewerTakeActions } from "./MediaViewer";
import type { VariationAction } from "./variations";
import { canMoreClips, canMoreStills, clipsFromPicture } from "./variations/variationsLogic";
import type { TFn } from "./qualityText";
import type { UseStoryboardResult } from "./useStoryboard";

/**
 * The footer under a shot's take shown large: Use this and Discard act on the take shown;
 * More clips from this picture and More pictures open the Variations panel with the count ready. `makeOff` is why
 * making is off (the lead holds the project, the shot is locked), or null.
 */
export function planTakeActions(
  shot: StoryboardShot,
  story: Pick<UseStoryboardResult, "op" | "busy">,
  onVariations: (start: { action: VariationAction; takeId?: string }) => void,
  makeOff: string | null,
): ViewerTakeActions {
  const fromPicture = clipsFromPicture(shot);
  return {
    activeTake: shot.activeTake,
    onUse: (takeId) => void story.op("pick_take", { shotId: shot.id, takeId }),
    onMoreClips: canMoreClips(shot) ? (takeId) => onVariations({ action: "more-clips", ...(fromPicture ? { takeId } : {}) }) : undefined,
    fromPicture,
    onMorePictures: canMoreStills(shot) ? () => onVariations({ action: "more-stills" }) : undefined,
    onDiscard: (takeId) => void story.op("remove_takes", { shotId: shot.id, takeIds: [takeId] }),
    makeOff,
    disabled: story.busy,
  };
}

/**
 * For a viewer that steps through several shots (the Board, the Overview's sheet): the footer for the item on screen,
 * acting on that item's shot as `planTakeActions` does. Making is off while the lead holds the project (`hold`) or the
 * shot is locked. No footer for an item that is not a shot's take (a cast picture).
 */
export function shotItemTakeActions(
  project: Pick<StoryboardProject, "shots">,
  story: Pick<UseStoryboardResult, "op" | "busy">,
  hold: string | null,
  t: TFn,
  onVariations: (shotId: string, start: { action: VariationAction; takeId?: string }) => void,
): (item: ViewerItem) => ViewerTakeActions | undefined {
  return (item) => {
    const index = project.shots.findIndex((shot) => shot.id === item.shotId);
    if (index < 0 || !item.takeId) return undefined;
    const shot = project.shots[index];
    const locked = shot.locked ? t("variations.locked", { defaultValue: "Shot {n} is locked. Unlock it to make variations.", n: index + 1 }) : null;
    return planTakeActions(shot, story, (start) => onVariations(shot.id, start), hold ?? locked);
  };
}
