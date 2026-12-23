/**
 * The Board tab of a project (S-M2, item 8): a freestyle board. The project's shots (their stills) and its
 * characters, places and styles are picture cards on a plane that pans and zooms; drag them anywhere, select several,
 * and "Order these" turns where they sit into the film's shot order (one `reorder`, one Undo). Pictures dropped on the
 * board, or added from files, become new shots or reference pictures. Each shot card has its own chat (the Plan tab's
 * Rework flow) and the board has one chat (the project's direction chat). With a song attached, its sections run along
 * the bottom as a ruler. Card positions are saved with the project (`place_cards`), so they survive a reload and Undo
 * moves a card back. A shot's variations (its takes) show as a count on its card and as the compact Variations panel
 * in the side column; the toolbar opens the full panel for one shot, or asks for more of several at once. A shot's
 * picture shown large has the take footer, acting on that shot (More pictures and More clips open its panel ready).
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../../types";
import { useLeadHold } from "../lead/LeadHold";
import type { PlanChatDeps } from "../planChatDeps";
import { shotItemTakeActions } from "../PlanShotRow";
import type { TFn } from "../qualityText";
import type { ProjectTabId } from "../projectRoute";
import type { UseStoryboardResult } from "../useStoryboard";
import { BoardAddPictures } from "./BoardAddPictures";
import { BoardCanvas } from "./BoardCanvas";
import { boardViewerItems, orderShots, sameOrder, type Pos } from "./boardLogic";
import { BoardSide } from "./BoardSide";
import { BoardToolbar } from "./BoardToolbar";
import { MediaViewer } from "../MediaViewer";
import { MoreVariationsDialog, ShotVariations, type VariationAction } from "../variations";
import { useBoardInput } from "./useBoardInput";
import { useBoardPositions } from "./useBoardPositions";
import { useBoardView } from "./useBoardView";
import "../plan.css";
import "../song/song.css";
import "./board.css";

export interface BoardTabProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  chat: PlanChatDeps;
  onTab: (tab: ProjectTabId) => void;
}

export function BoardTab({ story, project, chat, onTab }: BoardTabProps) {
  const { t } = useTranslation("studio");
  const viewport = useRef<HTMLDivElement>(null);
  const positions = useBoardPositions(story, project);
  const view = useBoardView(viewport);
  const [selected, setSelectedRaw] = useState<string[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [multi, setMulti] = useState(false);
  const [adding, setAdding] = useState<{ files: File[]; at: Pos } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // The card whose picture is shown large (B1465); null while the viewer is closed.
  const [viewing, setViewing] = useState<string | null>(null);
  // What had focus when the viewer opened (a card, Open large): More pictures or More clips under it give focus back
  // there before the viewer closes, so the Variations panel they open gives it back there too.
  const viewerOpener = useRef<HTMLElement | null>(null);
  // The shot whose Variations panel is open (with the count ready for `start`), and the shots a "More pictures… /
  // More clips…" dialog is for.
  const [variationsOf, setVariationsOf] = useState<{ shotId: string; start?: { action: VariationAction; takeId?: string } } | null>(null);
  const hold = useLeadHold();
  const [moreFor, setMoreFor] = useState<{ shotIds: string[]; action: "more-stills" | "more-clips" } | null>(null);
  const { cards, pos } = positions;

  // Cards that left the project (Undo, another tab, the agent) leave the selection too.
  const known = useMemo(() => new Set(cards.map((c) => c.id)), [cards]);
  const selection = selected.filter((id) => known.has(id));
  const setSelected = (ids: string[]) => setSelectedRaw(ids.filter((id, i) => known.has(id) && ids.indexOf(id) === i));
  const input = useBoardInput(viewport, cards, positions, view, { selected: selection, setSelected, current, setCurrent }, multi);

  // Show every card the first time the board opens.
  const fitted = useRef(false);
  useEffect(() => {
    if (fitted.current || cards.length === 0) return;
    fitted.current = true;
    view.fit(Object.values(pos));
  }, [cards.length, pos, view]);

  const viewable = cards.filter((c) => c.image);
  const cardName = (c: (typeof cards)[number]) =>
    c.kind === "shot"
      ? `${t("board.shot.untitled", { defaultValue: "Shot {n}", n: c.number ?? 0 })}${c.title ? ` · ${c.title}` : ""}`
      : c.title || t("board.freestyle.unnamed", { defaultValue: "Unnamed" });
  const openViewer = (id: string) => {
    if (!viewable.some((c) => c.id === id)) return;
    viewerOpener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setViewing(id);
  };
  const viewerActions = shotItemTakeActions(project, story, hold, t as unknown as TFn, (shotId, start) => {
    viewerOpener.current?.focus();
    setViewing(null);
    setVariationsOf({ shotId, start });
  });
  const shotIds = project.shots.map((s) => s.id);
  const selectedShotIds = selection.filter((id) => shotIds.includes(id));
  const selectedShots = selectedShotIds.length;
  const variationsIndex = variationsOf ? shotIds.indexOf(variationsOf.shotId) : -1;
  const variationsShot = variationsIndex >= 0 ? project.shots[variationsIndex] : null;
  const nextOrder = orderShots(shotIds, selection, pos);
  const canOrder = shotIds.length > 1 && !sameOrder(nextOrder, shotIds);

  async function order() {
    if (!canOrder) return;
    if (await story.op("reorder", { order: nextOrder })) {
      setNotice(t("board.freestyle.ordered", { defaultValue: "Shot order set from the board. Undo puts it back." }));
    }
  }

  function centre(): Pos {
    const rect = viewport.current?.getBoundingClientRect();
    const v = view.view;
    return { x: ((rect?.width ?? 600) / 2 - v.x) / v.zoom, y: ((rect?.height ?? 400) / 2 - v.y) / v.zoom };
  }

  return (
    <div className="board-tab">
      <div className="board-tab__main">
        <BoardToolbar
          zoom={view.view.zoom}
          multi={multi}
          selectedCount={selection.length}
          selectedShots={selectedShots}
          canOrder={canOrder}
          orderOff={canOrder ? null : shotIds.length < 2
            ? t("board.freestyle.orderNeedsTwo", { defaultValue: "Needs two shots" })
            : t("board.freestyle.orderSame", { defaultValue: "Already in board order" })}
          busy={story.busy}
          onZoomIn={() => view.zoomBy(1.25)}
          onZoomOut={() => view.zoomBy(0.8)}
          onFit={() => view.fit(Object.values(pos))}
          onMulti={setMulti}
          onClear={() => setSelected([])}
          onOrder={() => void order()}
          onAddFiles={(files) => setAdding({ files, at: centre() })}
          onOpenLarge={selection.length === 1 && viewable.some((c) => c.id === selection[0]) ? () => openViewer(selection[0]) : undefined}
          onVariations={selectedShots === 1 ? () => setVariationsOf({ shotId: selectedShotIds[0] }) : undefined}
          onMorePictures={selectedShots >= 2 ? () => setMoreFor({ shotIds: selectedShotIds, action: "more-stills" }) : undefined}
          onMoreClips={selectedShots >= 2 ? () => setMoreFor({ shotIds: selectedShotIds, action: "more-clips" }) : undefined}
        />
        {/* The key help folds under "Keys" and the song hint sits above the board, where it is never cut off
            (STUDIO-18). The canvas still points at the key help for screen readers. */}
        <div className="board-tab__hints">
          <details className="board-tab__keys">
            <summary>{t("board.freestyle.keys", { defaultValue: "Keys" })}</summary>
            <p id="board-keys-hint" className="muted-text board-tab__hint">
              {t("board.freestyle.keysHint", { defaultValue: "Drag cards anywhere. Keys: arrows go to the next card; Space selects; arrows move selected cards (Shift for a bigger step, Alt goes to the next card instead); Escape clears." })}
            </p>
          </details>
          {project.song ? null : (
            <p className="muted-text board-tab__hint">
              {t("board.freestyle.noSong", { defaultValue: "In a music video, attach a song on the Shots step to see its sections along the bottom." })}
            </p>
          )}
        </div>
        <BoardCanvas
          projectId={project.id}
          viewport={viewport}
          positions={positions}
          view={view}
          selection={{ selected: selection, setSelected, current, setCurrent }}
          input={input}
          song={project.song ?? null}
          onDropPictures={(files, at) => setAdding({ files, at })}
          onOpenCard={openViewer}
        />
        <p className="muted-text board-tab__notice" role="status" aria-live="polite">{notice ?? ""}</p>
      </div>
      <BoardSide story={story} project={project} selected={selection} chat={chat} onTab={onTab} onClearSelection={() => setSelected([])} />
      {viewing && viewable.some((c) => c.id === viewing) ? (
        <MediaViewer
          projectId={project.id}
          items={boardViewerItems(cards, project, cardName)}
          start={viewable.findIndex((c) => c.id === viewing)}
          takeActions={viewerActions}
          onClose={() => setViewing(null)}
        />
      ) : null}
      {variationsShot ? (
        <ShotVariations
          key={`${variationsShot.id}:${variationsOf?.start?.action ?? ""}:${variationsOf?.start?.takeId ?? ""}`}
          projectId={project.id}
          project={project}
          shot={variationsShot}
          number={variationsIndex + 1}
          story={story}
          quality={story.guide?.quality.takes[variationsShot.id]}
          target={story.guide?.quality.target}
          draftSize={story.guide?.quality.draftSize}
          start={variationsOf?.start}
          onClose={() => setVariationsOf(null)}
        />
      ) : null}
      {moreFor ? <MoreVariationsDialog project={project} shotIds={moreFor.shotIds} action={moreFor.action} story={story} onClose={() => setMoreFor(null)} /> : null}
      {adding ? (
        <BoardAddPictures
          story={story}
          files={adding.files}
          at={adding.at}
          onCancel={() => setAdding(null)}
          onDone={(failed) => {
            setAdding(null);
            setNotice(
              failed.length > 0
                ? t("board.freestyle.addFailed", { defaultValue: "Not added: {names}", names: failed.join("; ") })
                : t("board.freestyle.added", { defaultValue: "Pictures added. Undo takes the last one off." }),
            );
          }}
        />
      ) : null}
    </div>
  );
}
