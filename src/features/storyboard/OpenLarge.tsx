/**
 * A picture or poster that opens large on a click (D0230): a button around the thumbnail and the viewer it opens.
 * Used where a thumbnail has no other job; a shot card and a cast card keep their own viewer state.
 */
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { MediaViewer, type ViewerItem } from "./MediaViewer";

export interface OpenLargeProps {
  projectId: string;
  items: ViewerItem[];
  start?: number;
  /** What the button opens, for screen readers ("Open shot 2 large"). */
  label: string;
  className?: string;
  children: ReactNode;
}

export function OpenLarge({ projectId, items, start = 0, label, className, children }: OpenLargeProps) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className={`open-large ${className ?? ""}`.trim()} aria-label={label}
        title={t("viewer.open", { defaultValue: "Open large" })} onClick={() => setOpen(true)}>
        {children}
      </button>
      {open ? <MediaViewer projectId={projectId} items={items} start={start} onClose={() => setOpen(false)} /> : null}
    </>
  );
}
