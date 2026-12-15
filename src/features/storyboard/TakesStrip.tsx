/**
 * The takes of one shot as small thumbnails. One radio group with a roving tabindex: Tab enters on the
 * active take, arrows / Home / End move focus, Enter or Space picks it (on the take in use: opens it large).
 * Each take goes by its name in the Variations panel ("Picture 2, clip 1"), with a short mark ("2·1") on it.
 */
import { useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardSize, StoryboardTake, StoryboardTakeQuality } from "../../types";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";
import { QualityTag } from "./QualityTag";
import { draftTag, takeQualityOf, type TFn } from "./qualityText";
import { nextTakeIndex, rovingTakeIndex } from "./storyboardLogic";
import { takeNames, takePlaces, takeShortName } from "./variations/variationsLogic";

export interface TakesStripProps {
  projectId: string;
  takes: StoryboardTake[];
  activeId: string | null;
  onPick: (takeId: string) => void;
  disabled?: boolean;
  /** A click (or Enter, Space) on the take in use opens it large; on another take it still picks that take. */
  onOpen?: (takeId: string) => void;
  /** Opens the side-by-side compare (S10); shown from two takes up. */
  onCompare?: () => void;
  /** False while the card is not the shot list's current card: no take is a Tab stop then. */
  tabStops?: boolean;
  /** What each take was made at (`guide.quality.takes[shotId]`); a take it lacks is read from its own settings. */
  quality?: Record<string, StoryboardTakeQuality>;
  /** The film's size, named in a draft's explanation. */
  target?: StoryboardSize | null;
  /** Shown at the end of the row, after Compare (the shot card's Variations button). */
  after?: ReactNode;
}

export function TakesStrip({ projectId, takes, activeId, onPick, disabled, onCompare, onOpen, tabStops = true, quality, target, after }: TakesStripProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const [focused, setFocused] = useState<number | null>(null);
  if (takes.length === 0) return null;
  const tabbable = rovingTakeIndex(takes.map((take) => take.id), activeId, focused);
  const nameOf = takeNames(tf, { takes });
  const places = takePlaces({ takes });

  const strip = (
    <div
      className="takes-strip"
      role="radiogroup"
      aria-label={t("board.takes.label", { defaultValue: "Takes" })}
    >
      {takes.map((take, index) => {
        const active = take.id === activeId;
        const takeQuality = takeQualityOf(take, quality?.[take.id]);
        const tag = draftTag(tf, takeQuality, target);
        const pick = active ? t("board.takes.active", { defaultValue: "Active take" }) : t("board.takes.pick", { defaultValue: "Use this take" });
        return (
          <button
            key={take.id}
            ref={(node) => {
              buttons.current[index] = node;
            }}
            type="button"
            role="radio"
            aria-checked={active}
            tabIndex={tabStops && index === tabbable ? 0 : -1}
            disabled={disabled}
            className={`takes-strip__take${active ? " takes-strip__take--active" : ""}`}
            title={[nameOf(take.id), pick, active && onOpen ? t("viewer.open", { defaultValue: "Open large" }) : null, tag?.title].filter(Boolean).join(". ")}
            aria-label={`${nameOf(take.id)}${active ? ` · ${t("board.takes.active", { defaultValue: "Active take" })}` : ""}${tag ? ` · ${tag.label}` : ""}`}
            onFocus={() => setFocused(index)}
            onKeyDown={(event) => {
              const next = nextTakeIndex(index, takes.length, event.key);
              if (next == null) return;
              event.preventDefault();
              buttons.current[next]?.focus();
            }}
            onClick={() => {
              if (!active) onPick(take.id);
              else onOpen?.(take.id);
            }}
          >
            {take.still ? (
              <ProjectImage projectId={projectId} rel={take.still} version={take.hashes.still} className="takes-strip__thumb" thumb={128} />
            ) : take.clip ? (
              <ProjectVideo projectId={projectId} rel={take.clip} version={take.hashes.clip} className="takes-strip__thumb" />
            ) : (
              <span className="takes-strip__thumb project-media-empty" />
            )}
            <QualityTag quality={takeQuality} target={target} variant="mini" />
            <span className="takes-strip__index">{places.has(take.id) ? takeShortName(tf, places.get(take.id)!) : index + 1}</span>
          </button>
        );
      })}
    </div>
  );
  const compare = onCompare && takes.length >= 2;
  if (!compare && !after) return strip;
  return (
    <div className="takes-strip__row">
      {strip}
      {compare ? (
        <button
          type="button"
          className="secondary-button takes-strip__compare"
          title={t("board.compare.openTitle", { defaultValue: "Two takes side by side, with what made each one." })}
          onClick={onCompare}
        >
          {t("board.compare.short", { defaultValue: "Compare" })}
        </button>
      ) : null}
      {after}
    </div>
  );
}
