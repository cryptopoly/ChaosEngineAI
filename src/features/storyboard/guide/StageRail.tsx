/**
 * The project's one navigation row (D0178, D0230, audit change 1): Overview, the Board, the stages of the film in
 * order, then the Editor, as one tab list (arrow keys, Home, End). Each stage reads done, now, needs a
 * look, under way, skipped or to do, and opens its tab (`navLogic.ts`). Stages that do not apply are hidden (no
 * song: Song and Lip sync), except that a Music video start shows and leads with the Song stage until a song is
 * attached. Without the guide the row names the tabs instead. The stage's sentence and button (`StagePanel`) sit
 * under the row, inside the same landmark.
 */
import { useEffect, useRef, type KeyboardEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardStageId } from "../../../types";
import type { ProjectTabId } from "../projectRoute";
import { nextTabIndex } from "../projectShellLogic";
import { navItemId, type NavItem } from "./navLogic";
import type { StageLook } from "./stageLogic";
import "./guide.css";

export interface StageRailProps {
  items: NavItem[];
  selected: NavItem | null;
  onSelect: (item: NavItem) => void;
  /** People, places and styles in the cast, shown on the Cast stage (or on the Cast tab without the guide). */
  castCount?: number;
  /** Shots changed since they were made, shown on Final (or on Storyboard without the guide). */
  staleCount?: number;
  /** The stage's sentence and button (`StagePanel`), under the row. */
  panel?: ReactNode;
}

/** The stage names and how a stage reads, shared with the panel under the row. */
export function useStageNames() {
  const { t } = useTranslation("studio");
  const names: Record<StoryboardStageId, string> = {
    song: t("guide.stage.song", { defaultValue: "Song" }),
    // The first stage is the cast (D0230): it carries the Cast tab's name, so it reads the same in every language.
    look: t("projectShell.tab.cast", { defaultValue: "Cast" }),
    shots: t("guide.stage.shots", { defaultValue: "Shots" }),
    drafts: t("guide.stage.drafts", { defaultValue: "Drafts" }),
    final: t("guide.stage.final", { defaultValue: "Final" }),
    lipsync: t("guide.stage.lipsync", { defaultValue: "Lip sync" }),
    sound: t("guide.stage.sound", { defaultValue: "Sound" }),
    check: t("guide.stage.check", { defaultValue: "Check" }),
    export: t("guide.stage.export", { defaultValue: "Export" }),
  };
  const looks: Record<StageLook, string> = {
    done: t("guide.look.done", { defaultValue: "Done" }),
    current: t("guide.look.current", { defaultValue: "Now" }),
    attention: t("guide.look.attention", { defaultValue: "Needs a look" }),
    progress: t("guide.look.progress", { defaultValue: "Under way" }),
    skipped: t("guide.look.skipped", { defaultValue: "Optional" }),
    todo: t("guide.look.todo", { defaultValue: "To do" }),
  };
  return { names, looks };
}

function CheckMark() {
  return (
    <svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <polyline points="5 12 10 17 19 7" />
    </svg>
  );
}

export function StageRail({ items, selected, onSelect, castCount = 0, staleCount = 0, panel }: StageRailProps) {
  const { t } = useTranslation("studio");
  const { names, looks } = useStageNames();
  const list = useRef<HTMLDivElement>(null);
  const tabNames: Record<ProjectTabId, string> = {
    overview: t("projectShell.tab.overview", { defaultValue: "Overview" }),
    plan: t("board.plan.tab", { defaultValue: "Plan" }),
    cast: t("projectShell.tab.cast", { defaultValue: "Cast" }),
    storyboard: t("projectShell.tab.storyboard", { defaultValue: "Storyboard" }),
    editor: t("projectShell.tab.editor", { defaultValue: "Editor" }),
    freestyle: t("board.freestyle.tab", { defaultValue: "Board" }),
    mixer: t("projectShell.tab.mixer", { defaultValue: "Mixer" }),
    export: t("projectShell.tab.export", { defaultValue: "Export" }),
  };
  const staleBadge = staleCount > 0 ? (
    <span className="project-shell__count project-shell__count--warning">
      {t("storyProjects.card.stale", { defaultValue: "{n} stale", n: staleCount })}
    </span>
  ) : null;
  const guided = items.some((item) => item.kind === "stage");

  function onKey(event: KeyboardEvent<HTMLDivElement>) {
    const index = selected ? items.findIndex((item) => item.key === selected.key) : -1;
    const next = nextTabIndex(Math.max(0, index), items.length, event.key);
    if (next === null) return;
    event.preventDefault();
    onSelect(items[next]);
    requestAnimationFrame(() => list.current?.querySelector<HTMLElement>(`#${navItemId(items[next])}`)?.focus({ preventScroll: true }));
  }

  // On a phone the row is one line that scrolls sideways (B1402): keep the open item in view, centred. Only the row
  // scrolls; the page does not move. A row that fits (every wider window) is left alone.
  useEffect(() => {
    const box = list.current;
    if (!box || box.scrollWidth <= box.clientWidth + 1) return;
    const item = box.querySelector<HTMLElement>('[aria-selected="true"]');
    if (!item) return;
    const boxRect = box.getBoundingClientRect();
    const itemRect = item.getBoundingClientRect();
    box.scrollLeft += itemRect.left - boxRect.left - (boxRect.width - itemRect.width) / 2;
  }, [selected?.key]);

  return (
    <nav className="stage-rail" aria-label={t("guide.label", { defaultValue: "Stages of the film" })}>
      <div className="stage-rail__row">
        <div className="stage-rail__list" role="tablist" aria-label={t("projectShell.tabsLabel", { defaultValue: "Project" })} ref={list} onKeyDown={onKey}>
          {items.map((item) => {
            const isSelected = item.key === selected?.key;
            const common = {
              type: "button" as const,
              role: "tab",
              id: navItemId(item),
              "aria-selected": isSelected,
              "aria-controls": `project-panel-${item.tab}`,
              tabIndex: isSelected || (!selected && item.key === items[0]?.key) ? 0 : -1,
              onClick: () => onSelect(item),
            };
            if (item.kind === "stage") {
              const { stage, look, current, number } = item.rail;
              return (
                <button
                  key={item.key}
                  {...common}
                  className={`stage-rail__step stage-rail__step--${look}${current ? " is-current" : ""}${isSelected ? " is-shown" : ""}`}
                  aria-current={current ? "step" : undefined}
                  title={stage.message}
                >
                  <span className="stage-rail__mark" aria-hidden="true">
                    {look === "done" ? <CheckMark /> : number}
                  </span>
                  <span className="stage-rail__name">
                    {names[stage.id]}
                    {stage.id === "look" && castCount > 0 ? <> <span className="project-shell__count">{castCount}</span></> : null}
                    {stage.id === "final" ? staleBadge : null}
                  </span>
                  <span className="stage-rail__look">{looks[look]}</span>
                </button>
              );
            }
            return (
              <button key={item.key} {...common} className={`stage-rail__step stage-rail__step--tab${isSelected ? " is-shown" : ""}`}>
                <span className="stage-rail__name">
                  {tabNames[item.tab]}
                  {item.tab === "cast" && castCount > 0 ? <span className="project-shell__count">{castCount}</span> : null}
                  {item.tab === "storyboard" && !guided ? staleBadge : null}
                </span>
              </button>
            );
          })}
        </div>
      </div>
      {panel}
    </nav>
  );
}
