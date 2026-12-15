/**
 * What the Pictures and Clips rows open over the step: a picture or clip shown large, the shot's editor (also when
 * another step asks for one field of a shot), and every take of the shot in the Variations panel (Compare, Discard).
 * Plus the hook that brings a shot another step asked for into view.
 */
import { useEffect, type RefObject } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardGuide, StoryboardProject } from "../../../../types";
import { MediaViewer, shotViewerItems } from "../../MediaViewer";
import type { ProjectWorkspaceDeps } from "../../ProjectShell";
import { ShotEditorDrawer } from "../../ShotEditorDrawer";
import type { TFn } from "../../qualityText";
import { isBatchRunning } from "../../storyboardLogic";
import type { UseStoryboardResult } from "../../useStoryboard";
import { ShotVariations } from "../../variations/ShotVariations";
import { takeNames } from "../../variations/variationsLogic";
import type { FlowStepProps } from "../stepProps";

export type Overlay =
  | { kind: "view"; shotId: string; takeId: string; prefer: "clip" | "still" }
  | { kind: "edit"; shotId: string; field?: "length" }
  | { kind: "takes"; shotId: string };

export function ShotOverlays({ overlay, onClose, story, project, guide, deps }: {
  overlay: Overlay | null;
  onClose: () => void;
  story: UseStoryboardResult;
  project: StoryboardProject;
  guide: StoryboardGuide | null;
  deps: ProjectWorkspaceDeps;
}) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const index = overlay ? project.shots.findIndex((s) => s.id === overlay.shotId) : -1;
  const shot = index >= 0 ? project.shots[index] : null;
  if (!overlay || !shot) return null;
  const shotName = t("board.shot.untitled", { defaultValue: "Shot {n}", n: index + 1 });
  if (overlay.kind === "view") {
    const name = takeNames(tf, shot);
    return (
      <MediaViewer projectId={project.id} {...shotViewerItems(shot, (_n, item) => `${shotName} · ${name(item.id)}`, overlay.takeId, overlay.prefer)} onClose={onClose} />
    );
  }
  if (overlay.kind === "edit") {
    return (
      <ShotEditorDrawer key={shot.id} project={project} shot={shot} index={index} imageGallery={deps.imageGallery} videoGallery={deps.videoGallery}
        busy={story.busy} batchRunning={isBatchRunning(story.batch)} op={story.op}
        onRedo={(what, shotId) => void story.startBatch(what, [shotId])}
        onClose={onClose} focusField={overlay.field} onRefreshGalleries={deps.refreshGalleries} />
    );
  }
  return (
    <ShotVariations key={shot.id} projectId={project.id} project={project} shot={shot} number={index + 1} story={story}
      quality={guide?.quality?.takes?.[shot.id]} target={guide?.quality?.target ?? null} draftSize={guide?.quality?.draftSize ?? null}
      onClose={onClose} />
  );
}

/** A shot another step asked for: brought into view once on arrival, its editor opened when a field was named. */
export function useShotRequests(focus: FlowStepProps["focus"], list: RefObject<HTMLElement | null>, setOverlay: (overlay: Overlay) => void) {
  const show = (shotId: string) =>
    requestAnimationFrame(() => {
      const row = list.current?.querySelector<HTMLElement>(`[data-shot-row="${shotId}"]`);
      row?.focus();
      row?.scrollIntoView?.({ block: "nearest" });
    });
  useEffect(() => {
    if (!focus.shotId) return;
    show(focus.shotId);
    focus.onFocused();
  }, [focus.shotId]); // once per request: the callbacks are not dependencies
  useEffect(() => {
    // "words" asks for the shot on Shots, where its words are edited; only a length opens the editor here.
    if (!focus.editRequest || focus.editRequest.field === "words") return;
    setOverlay({ kind: "edit", shotId: focus.editRequest.shotId, field: focus.editRequest.field });
    show(focus.editRequest.shotId);
    focus.onEditRequestHandled();
  }, [focus.editRequest]); // once per request
}
