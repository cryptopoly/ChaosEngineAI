/**
 * The project shell's header (D-65, D0178; the step flow, schema 4): one row with the back link to the list, the
 * step bar (the steps, then the Board and the Editor; `guide/StageRail.tsx`), "Do the rest for me" (the project lead,
 * for now), Project settings (name and format, in a popover), Undo and Redo and the "Changed elsewhere" chip; under
 * it the step line. The workspace header above names the project, so this one does not repeat it.
 */
import "./guide/guide.css";
import "./projectNav.css";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon, RedoIcon, UndoIcon } from "../../components/icons/ActionIcons";
import type { StoryboardProject } from "../../types";
import type { NavItem } from "./guide/navLogic";
import { StageRail } from "./guide/StageRail";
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
  /** The navigation row (`guide/navLogic.ts`); the shell keeps which stage was picked. */
  nav: ProjectNav;
  /** The Project settings button and popover. */
  settings?: ReactNode;
  /** The stage's sentence and button, shown under the navigation row. */
  stagePanel?: ReactNode;
  /** "Do the rest for me": hands the film to the project lead (absent: no button, e.g. an Editor project). */
  onDoTheRest?: () => void;
}

function ChevronLeft() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="15 18 9 12 15 6" />
    </svg>
  );
}

export function ProjectShellHeader({
  project, busy, conflict, onDismissConflict, onBack, onUndo, onRedo, nav, settings, stagePanel, onDoTheRest,
}: ProjectShellHeaderProps) {
  const { t } = useTranslation("studio");
  const castCount = project ? project.references.characters.length + project.references.places.length : 0;
  const stale = project ? staleCount(project) : 0;

  return (
    <header className="project-shell__header">
      <div className="project-shell__top">
        <button type="button" className="project-shell__back" onClick={onBack}>
          <ChevronLeft />
          {t("projectShell.back", { defaultValue: "Projects" })}
        </button>
        <StageRail items={nav.items} selected={nav.selected} onSelect={nav.onSelect} castCount={castCount} staleCount={stale} panel={stagePanel} />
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
          {onDoTheRest && project ? (
            <button type="button" className="secondary-button project-shell__do-rest" onClick={onDoTheRest}>
              {t("flow.doTheRest", { defaultValue: "Do the rest for me" })}
            </button>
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
