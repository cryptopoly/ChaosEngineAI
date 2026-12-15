/**
 * A project picture or clip, large (B1465): a modal dialog over the project, opened from a shot card's picture,
 * a take, a cast picture or a board card. Escape or a click outside closes it and focus goes back to what opened
 * it; with several items the arrow keys, Home and End (or the Previous and Next buttons) step through them. A clip
 * plays with the player's own controls. Built on the dialog shell the other project dialogs use. A shot's take shown
 * large can carry a footer (`takeActions`): Use this (or In the film), More clips from this picture, More pictures,
 * Discard.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronLeftIcon, ChevronRightIcon, CloseIcon } from "../../components/icons/ActionIcons";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import type { StoryboardShot, StoryboardTake } from "../../types";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";
import "./variations/variations.css";

export interface ViewerItem {
  /** Project-relative file. */
  rel: string;
  version?: string | null;
  kind: "still" | "clip";
  label: string;
  /** The shot take this item shows: the footer's actions work on it. Absent for a cast picture. */
  takeId?: string;
  /** The shot the take belongs to, in a viewer that steps through several shots (the Board, the Overview's sheet). */
  shotId?: string;
  /** The take holds a still, so More clips from this picture can start from it. */
  hasStill?: boolean;
}

/** What the footer under a shot's take can do. Each action left out has no button. */
export interface ViewerTakeActions {
  /** The take the film uses: its footer reads "In the film" instead of Use this, and it cannot be discarded. */
  activeTake: string | null;
  onUse?: (takeId: string) => void;
  /** More clips from the take's picture; offered on a take with a still (`fromPicture`), or plainly ("More clips"). */
  onMoreClips?: (takeId: string) => void;
  /** The shot makes its clips from a picture: More clips names the picture and needs a take with a still. */
  fromPicture?: boolean;
  onMorePictures?: () => void;
  onDiscard?: (takeId: string) => void;
  /** Why making is off (the lead holds the project); the making buttons are off with it as their title. */
  makeOff?: string | null;
  /** An edit is in flight: every button waits. */
  disabled?: boolean;
}

/** Where a key takes the viewer among `count` items; null for a key it does not use (or a single item). */
export function viewerStep(index: number, count: number, key: string): number | null {
  if (count < 2) return null;
  if (key === "ArrowRight") return Math.min(count - 1, index + 1);
  if (key === "ArrowLeft") return Math.max(0, index - 1);
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}

/**
 * A shot's takes as viewer items (a take's clip when it has one, unless `prefer` is "still"), and where to start:
 * on `takeId`, else on the shot's active take. `takeLabel` gets the take's 1-based place and the take.
 */
export function shotViewerItems(
  shot: StoryboardShot,
  takeLabel: (n: number, take: StoryboardTake) => string,
  takeId?: string | null,
  prefer: "clip" | "still" = "clip",
): { items: ViewerItem[]; start: number } {
  const items: ViewerItem[] = [];
  let start = 0;
  shot.takes.forEach((take, index) => {
    const clip = take.clip && (prefer === "clip" || !take.still);
    const rel = clip ? take.clip : take.still;
    if (!rel) return;
    if (take.id === (takeId ?? shot.activeTake)) start = items.length;
    items.push({ rel, version: clip ? take.hashes.clip : take.hashes.still, kind: clip ? "clip" : "still", label: takeLabel(index + 1, take), takeId: take.id, hasStill: Boolean(take.still) });
  });
  return { items, start };
}

export interface MediaViewerProps {
  projectId: string;
  items: ViewerItem[];
  start?: number;
  onClose: () => void;
  /**
   * A footer of actions under an item that is a shot's take (`item.takeId`). A viewer of several shots gives each item
   * its own shot's actions (a function of the item on screen).
   */
  takeActions?: ViewerTakeActions | ((item: ViewerItem) => ViewerTakeActions | undefined);
}

/** The footer's buttons for one item, in order; none for an item that is not a take. Pure so it is tested. */
export function viewerFooterActions(
  item: Pick<ViewerItem, "takeId" | "hasStill">,
  actions: ViewerTakeActions | undefined,
): ("in-film" | "use" | "more-clips" | "more-pictures" | "discard")[] {
  const id = item.takeId;
  if (!actions || !id) return [];
  const inFilm = id === actions.activeTake;
  const out: ("in-film" | "use" | "more-clips" | "more-pictures" | "discard")[] = [];
  if (inFilm) out.push("in-film");
  else if (actions.onUse) out.push("use");
  if (actions.onMoreClips && (!actions.fromPicture || item.hasStill !== false)) out.push("more-clips");
  if (actions.onMorePictures) out.push("more-pictures");
  if (actions.onDiscard && !inFilm) out.push("discard");
  return out;
}

export function MediaViewer({ projectId, items, start = 0, onClose, takeActions }: MediaViewerProps) {
  const { t } = useTranslation("studio");
  const dialog = useRef<HTMLDivElement>(null);
  useDialogFocus(dialog, { onEscape: onClose, initialFocus: "container" });
  const [picked, setIndex] = useState(() => Math.min(Math.max(0, start), Math.max(0, items.length - 1)));
  // The list can get shorter under an open viewer (a shot removed while the lead works). Past its end the viewer
  // rendered nothing while what opened it still held it open, and the dialog's keys stayed caught.
  const index = Math.min(picked, items.length - 1);
  const item = items[index];
  const empty = items.length === 0;
  useEffect(() => {
    if (empty) onClose();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [empty]);
  if (!item) return null;
  const several = items.length > 1;
  const actions = typeof takeActions === "function" ? takeActions(item) : takeActions;
  const footer = viewerFooterActions(item, actions);
  const makeOff = actions?.makeOff ?? null;
  const busy = Boolean(actions?.disabled);
  return (
    <div className="modal-overlay picker-overlay" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div
        ref={dialog}
        className="modal-content media-viewer"
        role="dialog"
        aria-modal="true"
        aria-label={item.label}
        tabIndex={-1}
        onKeyDown={(event) => {
          // The clip player's own keys (arrows seek) stay with the player.
          if (event.target instanceof HTMLVideoElement) return;
          const next = viewerStep(index, items.length, event.key);
          if (next === null) return;
          event.preventDefault();
          setIndex(next);
        }}
      >
        <div className="media-viewer__head">
          <p className="media-viewer__title" aria-live="polite">
            {item.label}
            {several ? <span className="muted-text"> · {t("viewer.place", { defaultValue: "{n} of {count}", n: index + 1, count: items.length })}</span> : null}
          </p>
          <div className="media-viewer__actions">
            {several ? (
              <>
                <button
                  type="button"
                  className="secondary-button icon-button"
                  disabled={index === 0}
                  aria-label={t("viewer.previous", { defaultValue: "Previous" })}
                  title={t("viewer.previous", { defaultValue: "Previous" })}
                  onClick={() => setIndex(index - 1)}
                >
                  <ChevronLeftIcon />
                </button>
                <button
                  type="button"
                  className="secondary-button icon-button"
                  disabled={index === items.length - 1}
                  aria-label={t("viewer.next", { defaultValue: "Next" })}
                  title={t("viewer.next", { defaultValue: "Next" })}
                  onClick={() => setIndex(index + 1)}
                >
                  <ChevronRightIcon />
                </button>
              </>
            ) : null}
            <button
              type="button"
              className="secondary-button icon-button"
              aria-label={t("storyboard.close", { defaultValue: "Close" })}
              title={t("storyboard.close", { defaultValue: "Close" })}
              onClick={onClose}
            >
              <CloseIcon />
            </button>
          </div>
        </div>
        <div className="media-viewer__stage" data-kind={item.kind}>
          {item.kind === "clip" ? (
            <ProjectVideo key={item.rel} projectId={projectId} rel={item.rel} version={item.version} className="media-viewer__media" controls autoPlay />
          ) : (
            <ProjectImage key={item.rel} projectId={projectId} rel={item.rel} version={item.version} className="media-viewer__media" alt={item.label} />
          )}
        </div>
        {footer.length > 0 && item.takeId ? (
          <div className="media-viewer__footer" role="group" aria-label={t("viewer.footer", { defaultValue: "This take" })}>
            {footer.map((action) => {
              const id = item.takeId as string;
              switch (action) {
                case "in-film":
                  return <span key={action} className="badge accent">{t("variations.mark.inFilm", { defaultValue: "In the film" })}</span>;
                case "use":
                  return (
                    <button key={action} type="button" className="primary-button" disabled={busy} onClick={() => actions?.onUse?.(id)}>
                      {t("variations.use", { defaultValue: "Use this" })}
                    </button>
                  );
                case "more-clips":
                  return (
                    <button key={action} type="button" className="secondary-button" disabled={busy || makeOff !== null} title={makeOff ?? undefined}
                      onClick={() => actions?.onMoreClips?.(id)}>
                      {actions?.fromPicture
                        ? t("variations.moreClipsFrom", { defaultValue: "More clips from this picture" })
                        : t("variations.moreClips", { defaultValue: "More clips" })}
                    </button>
                  );
                case "more-pictures":
                  return (
                    <button key={action} type="button" className="secondary-button" disabled={busy || makeOff !== null} title={makeOff ?? undefined}
                      onClick={() => actions?.onMorePictures?.()}>
                      {t("variations.morePictures", { defaultValue: "More pictures" })}
                    </button>
                  );
                default:
                  return (
                    <button key={action} type="button" className="secondary-button" disabled={busy} onClick={() => actions?.onDiscard?.(id)}>
                      {t("variations.discard", { defaultValue: "Discard" })}
                    </button>
                  );
              }
            })}
          </div>
        ) : null}
      </div>
    </div>
  );
}
