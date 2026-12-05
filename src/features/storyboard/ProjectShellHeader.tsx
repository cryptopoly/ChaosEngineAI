/**
 * The project shell's header (D-65, D0178): one row with the back link to the list, the navigation row (Overview,
 * the stages, Cast; `guide/StageRail.tsx`), Project settings (name and format, in a popover), Undo and Redo and the
 * "Changed elsewhere" chip; under it the stage's one sentence and one button. The workspace header above names the
 * project, so this one does not repeat it. The Board waits behind "More" until it has cards placed on it (audit
 * change 12).
 */
import "./guide/guide.css";
import "./projectNav.css";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon, RedoIcon, UndoIcon } from "../../components/icons/ActionIcons";
import type { StoryboardProject } from "../../types";
import type { NavItem } from "./guide/navLogic";
import { StageRail } from "./guide/StageRail";
import type { ProjectTabId } from "./projectRoute";
import { staleCount } from "./storyboardLogic";

export interface ProjectNav {
  items: NavItem[];
  selected: NavItem | null;
  onSelect: (item: NavItem) => void;
}

export interface ProjectShellHeaderProps {
  project: StoryboardProject | null;
  busy: boolean;
  conflict: boolean;
  onDismissConflict: () => void;
  onBack: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onTab: (tab: ProjectTabId) => void;
  /** The navigation row (`guide/navLogic.ts`); the shell keeps which stage was picked. */
  nav: ProjectNav;
  /** The Project settings button and popover. */
  settings?: ReactNode;
  /** The stage's sentence and button, shown under the navigation row. */
  stagePanel?: ReactNode;
}

/** Audit change 12: "More" holds the Board until the board has cards placed on it. */
function MoreTabs({ label, hint, onOpen }: { label: string; hint: string; onOpen: () => void }) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (!wrap.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);
  return (
    <div
      className="project-shell__more"
      ref={wrap}
      onKeyDown={(event) => {
        if (event.key === "Escape" && open) {
          event.stopPropagation();
          setOpen(false);
        }
      }}
    >
      <button
        type="button"
        className="stage-rail__step stage-rail__step--tab"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <span className="stage-rail__name">{t("projectShell.more", { defaultValue: "More" })}</span>
      </button>
      {open ? (
        <ul className="project-shell__more-menu" role="menu">
          <li role="none">
            <button
              type="button"
              role="menuitem"
              className="project-shell__more-item"
              onClick={() => {
                setOpen(false);
                onOpen();
              }}
            >
              <span>{label}</span>
              <span className="project-shell__more-hint">{hint}</span>
            </button>
          </li>
        </ul>
      ) : null}
    </div>
  );
}

function ChevronLeft() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="15 18 9 12 15 6" />
    </svg>
  );
}

export function ProjectShellHeader({
  project, busy, conflict, onDismissConflict, onBack, onUndo, onRedo, onTab, nav, settings, stagePanel,
}: ProjectShellHeaderProps) {
  const { t } = useTranslation("studio");
  const castCount = project ? project.references.characters.length + project.references.places.length + (project.references.styles?.length ?? 0) : 0;
  const stale = project ? staleCount(project) : 0;
  const boardShown = nav.items.some((item) => item.tab === "freestyle");

  return (
    <header className="project-shell__header">
      <div className="project-shell__top">
        <button type="button" className="project-shell__back" onClick={onBack}>
          <ChevronLeft />
          {t("projectShell.back", { defaultValue: "Projects" })}
        </button>
        <StageRail items={nav.items} selected={nav.selected} onSelect={nav.onSelect} castCount={castCount} staleCount={stale} panel={stagePanel}>
          {boardShown ? null : (
            <MoreTabs
              label={t("board.freestyle.tab", { defaultValue: "Board" })}
              hint={t("projectShell.boardHint", { defaultValue: "Lay the shots and the cast out freely" })}
              onOpen={() => onTab("freestyle")}
            />
          )}
        </StageRail>
        <div className="project-shell__actions">
          {conflict ? (
            <span className="badge warning conflict-chip" role="status">
              {t("board.conflictNotice", { defaultValue: "Changed elsewhere; showing the latest" })}
              <button
                type="button"
                className="conflict-chip__dismiss"
                aria-label={t("storyboard.dismiss", { defaultValue: "Dismiss" })}
                onClick={onDismissConflict}
              >
                <CloseIcon aria-hidden="true" />
              </button>
            </span>
          ) : null}
          {settings}
          <button type="button" className="secondary-button" disabled={busy || !project || project.undoStack.length === 0} onClick={onUndo}>
            <UndoIcon /> {t("board.undo", { defaultValue: "Undo" })}
          </button>
          <button type="button" className="secondary-button" disabled={busy || !project || project.redoStack.length === 0} onClick={onRedo}>
            <RedoIcon /> {t("board.redo", { defaultValue: "Redo" })}
          </button>
        </div>
      </div>
    </header>
  );
}
