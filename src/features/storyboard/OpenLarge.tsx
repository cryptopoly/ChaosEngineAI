/**
 * A picture or poster that opens large on a click (D0230): a button around the thumbnail and the viewer it opens.
 * Used where a thumbnail has no other job; a shot card and a cast card keep their own viewer state. A shot's take
 * can carry the viewer's footer (`takeActions`); More clips and More pictures close the viewer before they go on.
 */
import { useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { MediaViewer, type MediaViewerProps, type ViewerItem, type ViewerTakeActions } from "./MediaViewer";

/** The footer with More clips and More pictures giving focus back (`handOff`) before they go on. */
function handingOff(actions: ViewerTakeActions | undefined, handOff: () => void): ViewerTakeActions | undefined {
  if (!actions) return undefined;
  const { onMoreClips, onMorePictures } = actions;
  return {
    ...actions,
    onMoreClips: onMoreClips
      ? (takeId) => {
          handOff();
          onMoreClips(takeId);
        }
      : undefined,
    onMorePictures: onMorePictures
      ? () => {
          handOff();
          onMorePictures();
        }
      : undefined,
  };
}

export interface OpenLargeProps {
  projectId: string;
  items: ViewerItem[];
  start?: number;
  /** What the button opens, for screen readers ("Open shot 2 large"). */
  label: string;
  className?: string;
  children: ReactNode;
  /** The footer under a shot's take (Use this, More clips from this picture, More pictures, Discard), or each item's. */
  takeActions?: MediaViewerProps["takeActions"];
}

export function OpenLarge({ projectId, items, start = 0, label, className, children, takeActions }: OpenLargeProps) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  // Focus goes back to the picture before the viewer closes, so what opens next (the Variations panel) gives it back
  // there when it closes; the viewer's own button is gone by then.
  const handOff = () => {
    button.current?.focus();
    setOpen(false);
  };
  const footer = typeof takeActions === "function" ? (item: ViewerItem) => handingOff(takeActions(item), handOff) : handingOff(takeActions, handOff);
  return (
    <>
      <button ref={button} type="button" className={`open-large ${className ?? ""}`.trim()} aria-label={label}
        title={t("viewer.open", { defaultValue: "Open large" })} onClick={() => setOpen(true)}>
        {children}
      </button>
      {open ? <MediaViewer projectId={projectId} items={items} start={start} onClose={() => setOpen(false)} takeActions={footer} /> : null}
    </>
  );
}
