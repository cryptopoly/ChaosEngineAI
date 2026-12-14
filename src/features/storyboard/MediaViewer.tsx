/**
 * A project picture or clip, large (B1465): a modal dialog over the project, opened from a shot card's picture,
 * a take, a cast picture or a board card. Escape or a click outside closes it and focus goes back to what opened
 * it; with several items the arrow keys, Home and End (or the Previous and Next buttons) step through them. A clip
 * plays with the player's own controls. Built on the dialog shell the other project dialogs use.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronLeftIcon, ChevronRightIcon, CloseIcon } from "../../components/icons/ActionIcons";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import type { StoryboardShot } from "../../types";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";

export interface ViewerItem {
  /** Project-relative file. */
  rel: string;
  version?: string | null;
  kind: "still" | "clip";
  label: string;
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
 * on `takeId`, else on the shot's active take.
 */
export function shotViewerItems(
  shot: StoryboardShot,
  takeLabel: (n: number) => string,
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
    items.push({ rel, version: clip ? take.hashes.clip : take.hashes.still, kind: clip ? "clip" : "still", label: takeLabel(index + 1) });
  });
  return { items, start };
}

export interface MediaViewerProps {
  projectId: string;
  items: ViewerItem[];
  start?: number;
  onClose: () => void;
}

export function MediaViewer({ projectId, items, start = 0, onClose }: MediaViewerProps) {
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
      </div>
    </div>
  );
}
