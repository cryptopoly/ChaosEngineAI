/**
 * One tile of the Variations panel: a picture or a clip of the shot, its marks (In the film, New, Draft with its size,
 * Clip is behind) and what can be done with it (Use this, Discard, pick for Compare). A click opens it large. A clip
 * plays muted while the pointer is over it or it has focus, unless the system asks for reduced motion; until then it
 * shows its picture, and the clip itself is not fetched.
 * `PlaceholderTile` stands for a variation a running run has not made yet.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { TrashIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardBatchResult, StoryboardSize, StoryboardTake, StoryboardTakeQuality } from "../../../types";
import { failureSentence } from "../failureText";
import { ProjectImage, useProjectFileUrl } from "../ProjectMedia";
import { QualityTag } from "../QualityTag";
import { draftTag, takeQualityOf, type TFn } from "../qualityText";
import type { VariationPlaceholder, VariationTile as TileModel } from "./variationsLogic";

/** Hover and focus play a clip only when the system does not ask for reduced motion. */
export function motionAllowed(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return true;
  return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** `still` is the picture shown until the clip first plays; without one the clip's own first frame is, near the screen. */
function HoverClip({ projectId, take, still, playing }: { projectId: string; take: StoryboardTake; still: string | null; playing: boolean }) {
  const [asked, setAsked] = useState(false);
  if (playing && !asked) setAsked(true);
  const holder = useRef<HTMLSpanElement>(null);
  const url = useProjectFileUrl(projectId, asked || !still ? take.clip : null, take.hashes.clip, still ? {} : { target: holder });
  const picture = useProjectFileUrl(projectId, still, take.hashes.still, { thumb: 256, target: holder });
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const node = video.current;
    if (!node) return;
    if (playing) {
      void node.play().catch(() => undefined);
    } else {
      node.pause();
      node.currentTime = 0.1;
    }
  }, [playing, url]);
  if (!url && picture) return <img className="variation-tile__media" src={picture} alt="" />;
  if (!url) return <span ref={holder} className="project-media-empty variation-tile__media" aria-hidden="true" />;
  return <video ref={video} className="variation-tile__media" src={`${url}#t=0.1`} poster={picture ?? undefined} muted loop playsInline preload="metadata" aria-hidden="true" />;
}

export interface VariationTileProps {
  projectId: string;
  tile: TileModel;
  /** What the tile shows as its name: "Picture 2" or "Clip 3". */
  name: string;
  /** The name a screen reader hears, when the short one needs its picture: "Picture 2, clip 3". */
  fullName?: string;
  quality?: StoryboardTakeQuality;
  target?: StoryboardSize | null;
  ticked: boolean;
  /** False while two other takes are ticked. */
  canTick: boolean;
  disabled?: boolean;
  /** Use this on a picture with no clip: the film leaves the shot out until its clip is made. */
  useTitle?: string;
  onOpen: () => void;
  onUse: () => void;
  onDiscard: () => void;
  onTick: (ticked: boolean) => void;
}

export function VariationTile({ projectId, tile, name, fullName = name, quality, target, ticked, canTick, disabled, useTitle, onOpen, onUse, onDiscard, onTick }: VariationTileProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const [playing, setPlaying] = useState(false);
  const take = tile.take;
  const clip = tile.kind === "clip";
  const takeQuality = takeQualityOf(take, quality);
  const tag = draftTag(tf, takeQuality, target);
  const marks = [
    tile.inFilm ? t("variations.mark.inFilm", { defaultValue: "In the film" }) : null,
    tile.isNew ? t("variations.mark.new", { defaultValue: "New" }) : null,
    tile.behind ? t("board.remake.outdatedBadge", { defaultValue: "Clip is behind" }) : null,
    tag?.label ?? null,
  ].filter((mark): mark is string => mark !== null);
  const play = (on: boolean) => setPlaying(on && clip && motionAllowed());
  return (
    <div
      className={`variation-tile variation-tile--${tile.kind}${tile.inFilm ? " variation-tile--in-film" : ""}${ticked ? " variation-tile--ticked" : ""}`}
      role="group"
      aria-label={name}
      data-take-id={take.id}
      onMouseEnter={() => play(true)}
      onMouseLeave={() => play(false)}
      onFocus={() => play(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) play(false);
      }}
    >
      <button
        type="button"
        className="variation-tile__open"
        aria-label={t("variations.tile.open", { defaultValue: "{name}: open large", name: [fullName, ...marks].join(", ") })}
        title={t("viewer.open", { defaultValue: "Open large" })}
        onClick={onOpen}
      >
        {clip ? (
          <HoverClip projectId={projectId} take={take} still={tile.behind ? null : take.still} playing={playing} />
        ) : (
          <ProjectImage projectId={projectId} rel={take.still} version={take.hashes.still} className="variation-tile__media" thumb={256} />
        )}
      </button>
      <div className="variation-tile__head">
        <span className="variation-tile__name">{name}</span>
        {tile.inFilm ? <span className="badge accent">{t("variations.mark.inFilm", { defaultValue: "In the film" })}</span> : null}
        {tile.isNew ? <span className="badge success">{t("variations.mark.new", { defaultValue: "New" })}</span> : null}
        {tile.behind ? <span className="badge warning" title={t("board.remake.outdatedTitle", { defaultValue: "This take has a new still; its clip was made from the old one. Redo the clip to match." })}>
          {t("board.remake.outdatedBadge", { defaultValue: "Clip is behind" })}
        </span> : null}
        <QualityTag quality={takeQuality} target={target} variant="inline" />
      </div>
      {tile.own ? (
        <div className="variation-tile__actions">
          {tile.canUse ? (
            <button type="button" className="secondary-button" disabled={disabled} title={useTitle} onClick={onUse}>
              {t("variations.use", { defaultValue: "Use this" })}
            </button>
          ) : null}
          {tile.canDiscard ? (
            <button
              type="button"
              className="secondary-button icon-button"
              disabled={disabled}
              aria-label={t("variations.discardOne", { defaultValue: "Discard {name}", name: fullName })}
              title={t("variations.discard", { defaultValue: "Discard" })}
              onClick={onDiscard}
            >
              <TrashIcon />
            </button>
          ) : null}
          <label className="check-row variation-tile__tick" title={canTick || ticked ? undefined : t("variations.compareTwo", { defaultValue: "Two at a time. Untick one first." })}>
            <input
              type="checkbox"
              checked={ticked}
              disabled={!canTick && !ticked}
              aria-label={t("variations.tick", { defaultValue: "Compare {name}", name: fullName })}
              onChange={(event) => onTick(event.target.checked)}
            />
            <span aria-hidden="true">{t("variations.compareShort", { defaultValue: "Compare" })}</span>
          </label>
        </div>
      ) : null}
    </div>
  );
}

export interface PlaceholderTileProps {
  placeholder: VariationPlaceholder;
  name: string;
  /** The live step of the one being made ("step 3 of 8"), when the backend reports it. */
  step?: { step: number; total: number } | null;
  /** Try again is off with this reason (the lead holds the project). */
  blocked?: string | null;
  onRetry?: () => void;
}

export function PlaceholderTile({ placeholder, name, step, blocked, onRetry }: PlaceholderTileProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const result: StoryboardBatchResult = placeholder.result;
  const state =
    placeholder.state === "queued"
      ? t("variations.placeholder.waiting", { defaultValue: "Waiting" })
      : placeholder.state === "running"
        ? step
          ? t("variations.placeholder.makingStep", { defaultValue: "Making… step {step} of {total}", step: step.step, total: step.total })
          : t("variations.placeholder.making", { defaultValue: "Making…" })
        : t("variations.placeholder.failed", { defaultValue: "Did not render" });
  return (
    <div className={`variation-tile variation-tile--placeholder variation-tile--${placeholder.state}`} role="group" aria-label={name} data-variation={placeholder.variation}>
      <div className="variation-tile__frame">
        <span>{state}</span>
      </div>
      <div className="variation-tile__head">
        <span className="variation-tile__name">{name}</span>
      </div>
      {placeholder.state === "failed" ? (
        <>
          <p className="variation-tile__error">{failureSentence(tf, { code: result.code ?? "unknown", kind: result.kind })}</p>
          {onRetry ? (
            <div className="variation-tile__actions">
              <button type="button" className="secondary-button" disabled={Boolean(blocked)} title={blocked ?? undefined} onClick={onRetry}>
                {t("variations.tryAgain", { defaultValue: "Try again" })}
              </button>
            </div>
          ) : null}
        </>
      ) : null}
    </div>
  );
}
