/**
 * Page-level actions shown in the workspace header, beside the page's one
 * title (D0176). A page renders `<PageHeaderActions>` anywhere in its tree
 * and the buttons appear in the header's right-hand slot. Where there is no
 * workspace header (a unit test, a page rendered on its own) they render in
 * place, so nothing is lost.
 */
import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

/** The id of the slot `WorkspaceHeader` renders. */
export const PAGE_HEADER_ACTIONS_ID = "workspace-header-actions";

function findSlot(): HTMLElement | null {
  return typeof document === "undefined" ? null : document.getElementById(PAGE_HEADER_ACTIONS_ID);
}

export function PageHeaderActions({ children }: { children: ReactNode }) {
  const [slot, setSlot] = useState<HTMLElement | null>(findSlot);
  // The header can mount in the same commit as the page: look again once both are in the document.
  useEffect(() => {
    setSlot(findSlot());
  }, []);
  return slot ? createPortal(children, slot) : <>{children}</>;
}
