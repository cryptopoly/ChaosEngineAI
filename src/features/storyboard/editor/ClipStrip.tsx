/**
 * The Editor's clip strip (D0224): every video and picture in film order as a card with its first frame, name and
 * length. Drag a card to move it, or use its arrow buttons (keyboard); click it to select it. The last tile adds
 * more files. A crossfade into a card shows as a small mark on its left edge.
 */
import { useState, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import { ChevronDownIcon, ChevronUpIcon, FilmIcon, GripIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardTimeline } from "../../../types";
import { formatClock, moveId, sameOrder } from "./editorLogic";

const DRAG_TYPE = "application/x-chaos-editor-clip";

export interface ClipStripProps {
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  selectedId: string | null;
  disabled: boolean;
  /** A loaded file's object URL (the player already holds them), for the first frame. */
  urlOf: (rel: string) => string | null;
  onSelect: (shotId: string) => void;
  onReorder: (order: string[]) => void;
  onAdd: () => void;
}

export function ClipStrip({ project, timeline, selectedId, disabled, urlOf, onSelect, onReorder, onAdd }: ClipStripProps) {
  const { t } = useTranslation("studio");
  const [over, setOver] = useState<number | null>(null);
  const ids = project.shots.map((shot) => shot.id);
  const move = (from: number, to: number) => {
    const next = moveId(ids, from, to);
    if (!sameOrder(next, ids)) onReorder(next);
  };
  const drop = (event: DragEvent, to: number) => {
    const id = event.dataTransfer.getData(DRAG_TYPE);
    setOver(null);
    if (!id) return;
    event.preventDefault();
    event.stopPropagation();
    const from = ids.indexOf(id);
    move(from, from < to ? to - 1 : to);
  };

  return (
    <ol className="editor-strip" aria-label={t("editor.strip.label", { defaultValue: "Clips in order" })}>
      {project.shots.map((shot, index) => {
        const span = timeline.shots.find((s) => s.id === shot.id);
        const take = shot.takes.find((x) => x.id === shot.activeTake);
        const clipUrl = take?.clip ? urlOf(take.clip) : null;
        const stillUrl = take?.still ? urlOf(take.still) : null;
        const name = shot.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: index + 1 });
        const selected = shot.id === selectedId;
        return (
          <li
            key={shot.id}
            className={`editor-strip__item${selected ? " is-selected" : ""}${over === index ? " is-over" : ""}`}
            onDragOver={(event) => {
              if (!event.dataTransfer.types.includes(DRAG_TYPE)) return;
              event.preventDefault();
              setOver(index);
            }}
            onDragLeave={() => setOver((o) => (o === index ? null : o))}
            onDrop={(event) => drop(event, index)}
          >
            {shot.transition.type === "crossfade" && index > 0 ? (
              <span className="editor-strip__fade" title={t("editor.clip.crossfade", { defaultValue: "Crossfade" })} aria-hidden="true" />
            ) : null}
            <button
              type="button"
              className="editor-strip__card"
              draggable={!disabled}
              aria-pressed={selected}
              aria-label={t("editor.strip.select", { defaultValue: "Select {name}", name })}
              onDragStart={(event) => {
                event.dataTransfer.setData(DRAG_TYPE, shot.id);
                event.dataTransfer.effectAllowed = "move";
              }}
              onClick={() => onSelect(shot.id)}
            >
              <span className="editor-strip__thumb">
                {clipUrl ? (
                  <video src={`${clipUrl}#t=${(span?.source_in ?? 0) + 0.05}`} muted playsInline preload="metadata" aria-hidden="true" />
                ) : stillUrl ? (
                  <img src={stillUrl} alt="" />
                ) : (
                  <FilmIcon width={22} height={22} />
                )}
                <span className="editor-strip__length">{formatClock(span?.duration ?? shot.seconds)}</span>
              </span>
              <span className="editor-strip__name" title={name}>
                <GripIcon width={12} height={12} />
                {name}
              </span>
            </button>
            <span className="editor-strip__moves">
              <button
                type="button"
                className="icon-button"
                disabled={disabled || index === 0}
                aria-label={t("editor.strip.earlier", { defaultValue: "Move {name} earlier", name })}
                onClick={() => move(index, index - 1)}
              >
                <ChevronUpIcon className="editor-strip__left" />
              </button>
              <button
                type="button"
                className="icon-button"
                disabled={disabled || index === project.shots.length - 1}
                aria-label={t("editor.strip.later", { defaultValue: "Move {name} later", name })}
                onClick={() => move(index, index + 1)}
              >
                <ChevronDownIcon className="editor-strip__right" />
              </button>
            </span>
          </li>
        );
      })}
      <li
        className={`editor-strip__item editor-strip__item--add${over === ids.length ? " is-over" : ""}`}
        onDragOver={(event) => {
          if (!event.dataTransfer.types.includes(DRAG_TYPE)) return;
          event.preventDefault();
          setOver(ids.length);
        }}
        onDrop={(event) => drop(event, ids.length)}
      >
        <button type="button" className="editor-strip__card editor-strip__add" disabled={disabled} onClick={onAdd}>
          <PlusIcon width={22} height={22} />
          <span>{t("editor.addMore", { defaultValue: "Add files" })}</span>
        </button>
      </li>
    </ol>
  );
}
