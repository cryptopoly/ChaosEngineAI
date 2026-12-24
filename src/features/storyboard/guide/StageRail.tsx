/**
 * The project's step bar (the step flow, schema 4): the steps of the film in order (Overview, Style, Cast, Shots,
 * Pictures, Clips, Timeline, Export), then the Board and the Editor as views outside the steps, as one tab list (arrow
 * keys, Home, End). Each step shows its number (a check once done) and a short status line from the backend ("3 of
 * 8", "Picked", "No music yet"), and opens its screen (`navLogic.ts`). Steps that do not apply are hidden (no song:
 * Song and Lip sync), except that a Music video start shows and leads with the Song step until a song is attached.
 * Without the guide the bar names the steps instead. The step line (`StagePanel`) sits under the bar, inside the
 * same landmark.
 */
import { useEffect, useRef, type KeyboardEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardStage, StoryboardStageId, StoryboardStageShort } from "../../../types";
import type { ProjectTabId } from "../projectRoute";
import { nextTabIndex } from "../projectShellLogic";
import { navItemId, VIEW_TABS, type NavItem } from "./navLogic";
import type { StageLook } from "./stageLogic";
import "./guide.css";

export interface StageRailProps {
  items: NavItem[];
  selected: NavItem | null;
  onSelect: (item: NavItem) => void;
  /** People and places in the cast, shown on the Cast step. */
  castCount?: number;
  /** Shots changed since they were made, shown on Clips. */
  staleCount?: number;
  /** The stage's sentence and button (`StagePanel`), under the row. */
  panel?: ReactNode;
}

/** The stage names and how a stage reads, shared with the panel under the row. */
export function useStageNames() {
  const { t } = useTranslation("studio");
  const names: Record<StoryboardStageId, string> = {
    overview: t("projectShell.tab.overview", { defaultValue: "Overview" }),
    song: t("guide.stage.song", { defaultValue: "Song" }),
    style: t("flow.step.style", { defaultValue: "Style" }),
    cast: t("projectShell.tab.cast", { defaultValue: "Cast" }),
    shots: t("guide.stage.shots", { defaultValue: "Shots" }),
    pictures: t("flow.step.pictures", { defaultValue: "Pictures" }),
    clips: t("flow.step.clips", { defaultValue: "Clips" }),
    lipsync: t("guide.stage.lipsync", { defaultValue: "Lip sync" }),
    timeline: t("flow.step.timeline", { defaultValue: "Timeline" }),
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
  /** The step's short status line ("3 of 8", "Picked"), or the look's word when the backend sent none. */
  const shortLine = (short: StoryboardStageShort | undefined, look: StageLook): string => {
    const n = short?.n ?? 0;
    const total = short?.total ?? 0;
    switch (short?.code) {
      case "todo":
        return t("flow.short.todo", { defaultValue: "To do" });
      case "done":
        return t("flow.short.done", { defaultValue: "Done" });
      case "no-brief":
        return t("flow.short.noBrief", { defaultValue: "No brief yet" });
      case "picked":
        return short.total ? t("flow.short.pickedCount", { defaultValue: "{n} picked", n }) : t("flow.short.picked", { defaultValue: "Picked" });
      case "in-film":
        return t("filmSteps.bar.inFilm", { defaultValue: "{n} of {total} in the film", n, total });
      case "pick-one":
        return t("flow.short.pickOne", { defaultValue: "Pick one" });
      case "skipped":
        return t("flow.short.skipped", { defaultValue: "Skipped" });
      case "no-cast":
        return t("flow.short.noCast", { defaultValue: "No cast" });
      case "count":
        return t("flow.short.count", { defaultValue: "{n} of {total}", n, total });
      case "shots":
        return t("flow.short.shots", { defaultValue: "{n, plural, one {# shot} other {# shots}}, {seconds} s", n, seconds: short.seconds ?? 0 });
      case "length":
        return t("flow.short.length", { defaultValue: "{seconds} s of {target} s", seconds: short.seconds ?? 0, target: short.target ?? 0 });
      case "blank":
        return t("flow.short.blank", { defaultValue: "{n} with no words", n });
      case "no-music":
        return t("flow.short.noMusic", { defaultValue: "No music" });
      case "no-music-yet":
        return t("flow.short.noMusicYet", { defaultValue: "No music yet" });
      case "music-in":
        return t("flow.short.musicIn", { defaultValue: "Music in" });
      case "song-in":
        return t("flow.short.songIn", { defaultValue: "Song in" });
      case "stops":
        return t("flow.short.stops", { defaultValue: "{n} to fix", n });
      case "exported":
        return t("flow.short.exported", { defaultValue: "Exported" });
      case "exported-part":
        return t("flow.short.exportedPart", { defaultValue: "Exported, {n} left out", n });
      case "making":
        return t("flow.short.making", { defaultValue: "Making" });
      case "paused":
        return t("flow.short.paused", { defaultValue: "Paused" });
      default:
        return looks[look];
    }
  };
  /** The step's sentence in the person's language; the backend's English one where the page does not know it. */
  const sentence = ({ say, message }: StoryboardStage): string =>
    say ? t(`filmSteps.line.${say.key}`, { ...say, defaultValue: message }) : message;
  return { names, shortLine, sentence };
}

/** The short line a step shows (m18): Export says To do, not "N to fix", until the clips are made; the step's own
 * line names the cast's count, so the name carries no count of its own. */
function railShort(stage: StoryboardStage): StoryboardStageShort | undefined {
  if (stage.id === "export" && stage.short?.code === "stops" && stage.status === "not-started") return { code: "todo" };
  return stage.short;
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
  const { names, shortLine, sentence } = useStageNames();
  const list = useRef<HTMLDivElement>(null);
  const tabNames: Record<ProjectTabId, string> = {
    overview: names.overview,
    style: names.style,
    cast: names.cast,
    shots: names.shots,
    pictures: names.pictures,
    clips: names.clips,
    timeline: names.timeline,
    export: t("projectShell.tab.export", { defaultValue: "Export" }),
    freestyle: t("board.freestyle.tab", { defaultValue: "Board" }),
    editor: t("projectShell.tab.editor", { defaultValue: "Editor" }),
  };
  // The comma is for a screen reader, which reads the name and the count as one word without it.
  const staleBadge = staleCount > 0 ? (
    <>
      <span className="sr-only">, </span>
      <span className="project-shell__count project-shell__count--warning">
        {t("storyProjects.card.stale", { defaultValue: "{n} stale", n: staleCount })}
      </span>
    </>
  ) : null;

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
          {items.map((item, index) => {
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
              // A render being made or paused on this step (review M2): a dot beside its short line.
              const live = stage.short?.code === "making" || stage.short?.code === "paused" ? stage.short.code : null;
              return (
                <button
                  key={item.key}
                  {...common}
                  className={`stage-rail__step stage-rail__step--${look}${current ? " is-current" : ""}${isSelected ? " is-shown" : ""}`}
                  aria-current={current ? "step" : undefined}
                  title={sentence(stage)}
                >
                  <span className="stage-rail__mark" aria-hidden="true">
                    {look === "done" && !isSelected ? <CheckMark /> : number}
                  </span>
                  <span className="stage-rail__name">
                    {names[stage.id]}
                    {stage.id === "clips" ? staleBadge : null}
                  </span>
                  <span className={`stage-rail__look${live ? ` stage-rail__look--${live}` : ""}`}>{shortLine(railShort(stage), look)}</span>
                </button>
              );
            }
            // The Board and the Editor are views, not steps: a quiet line sets them apart from the steps before them.
            const firstView = VIEW_TABS.has(item.tab) && !VIEW_TABS.has(items[index - 1]?.tab ?? item.tab);
            return (
              <button key={item.key} {...common}
                className={`stage-rail__step stage-rail__step--tab${VIEW_TABS.has(item.tab) ? " stage-rail__step--view" : ""}${firstView ? " stage-rail__step--first-view" : ""}${isSelected ? " is-shown" : ""}`}>
                <span className="stage-rail__name">
                  {tabNames[item.tab]}
                  {item.tab === "cast" && castCount > 0 ? <><span className="sr-only">, </span><span className="project-shell__count">{castCount}</span></> : null}
                  {item.tab === "clips" ? staleBadge : null}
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
