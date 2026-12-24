/**
 * The rough cut's picture (S9): one layer per shot (a muted clip, a held still, or a card for a shot with no
 * picture yet), the title and end cards and the corner logo of the brand kit (S15), the captions in the brand
 * look, and the loading bar. The player hook shows, fades and steps the layers; this only draws them. Used by
 * the "Play film" dialog and the Mixer's own transport.
 */
import { useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardCaptionLook, StoryboardSize } from "../../../types";
import { fillsFrame } from "../formatLogic";
import { draftTag, type TFn } from "../qualityText";
import { logoVisibleAt, type CutPiece, type RoughCut } from "./roughCutLogic";
import type { UseRoughCutResult } from "./useRoughCut";
import "./brand.css";

export interface RoughCutStageProps {
  cut: RoughCut;
  player: UseRoughCutResult;
  /** The frame shape: the export size. */
  width: number;
  height: number;
  /** The caption on screen now, or null. */
  caption: string | null;
  captionLook?: StoryboardCaptionLook | null;
  /** The shot chip and Draft badge over the picture. */
  current?: CutPiece;
  shotLabel: (piece: CutPiece) => string;
  className?: string;
  /** The film's size (`guide.quality.target`), named in the Draft tag's explanation. */
  target?: StoryboardSize | null;
}

/** Inline style for a family name the user picked: quoted, and only the characters a family name has. */
export function fontStack(family: string | null | undefined): string | undefined {
  const clean = (family ?? "").replace(/[^A-Za-z0-9 \-]/g, "").trim();
  return clean ? `"${clean}", var(--font-latin)` : undefined;
}

/** Says so when files of the film could not be read (the player asks again for the ones it may still get). */
export function RoughCutFailed({ failed }: { failed: string[] }) {
  const { t } = useTranslation("studio");
  if (!failed.length) return null;
  return (
    <p className="callout warning" role="alert">
      {t("board.preview.failed", {
        defaultValue: "{n, plural, one {# file could not be read; its part plays blank or silent.} other {# files could not be read; their parts play blank or silent.}}",
        n: failed.length,
      })}
    </p>
  );
}

export function RoughCutStage({ cut, player, width, height, caption, captionLook, current, shotLabel, className, target }: RoughCutStageProps) {
  const { t } = useTranslation("studio");
  const { timeS, ready, waiting, load } = player;
  const brand = cut.brand;
  const short = Math.min(width, height);
  const stageStyle = { "--cut-w": width, "--cut-h": height } as CSSProperties; // stage shape: the export frame
  const margin = { x: `${(4 * short) / width}%`, y: `${(4 * short) / height}%` };
  // The Draft chip carries the size the take was made at, with a plain explanation as its tooltip.
  const draft = current?.draft ? draftTag(t as unknown as TFn, current.quality, target) : null;
  const draftTitle = draft?.title;
  const logoUrl = brand?.logo ? player.urlOf(brand.logo) : null;
  const cardLogoUrl = brand?.cardLogo ? player.urlOf(brand.cardLogo) : null;
  const corner = brand?.corner ?? "bottom-right";
  const logoStyle: CSSProperties = {
    [corner.startsWith("top") ? "top" : "bottom"]: margin.y,
    [corner.endsWith("left") ? "left" : "right"]: margin.x,
  };
  const position = captionLook?.position ?? "bottom";
  const captionStyle: CSSProperties = {
    color: captionLook?.colour,
    fontFamily: fontStack(captionLook?.font),
  };
  // As the export does: a picture near the film's shape fills the stage, any other keeps its bars.
  const [natural, setNatural] = useState<Record<string, StoryboardSize>>({});
  const measured = (shotId: string, w: number, h: number) => setNatural((was) => ({ ...was, [shotId]: { width: w, height: h } }));
  const fit = (shotId: string): CSSProperties | undefined =>
    natural[shotId] && fillsFrame(natural[shotId], { width, height }) ? { objectFit: "cover" } : undefined;
  return (
    <div className={`rough-cut__stage${className ? ` ${className}` : ""}`} style={stageStyle}>
      {cut.pieces.map((piece) => {
        if (piece.media.kind === "card") {
          const look = brand?.look;
          return (
            <div
              key={piece.shotId}
              ref={(el) => player.registerLayer(piece.shotId, el)}
              className={`rough-cut__layer rough-cut__brand-card${cardLogoUrl && piece.media.text ? " rough-cut__brand-card--logo" : ""}`}
              style={{ background: look?.background, color: look?.colour, fontFamily: fontStack(look?.font) }}
              data-card={piece.media.which}
            >
              {cardLogoUrl ? <img className="rough-cut__brand-card-logo" src={cardLogoUrl} alt="" /> : null}
              {piece.media.text ? <span className="rough-cut__brand-card-text" dir="auto">{piece.media.text}</span> : null}
            </div>
          );
        }
        if (piece.media.kind === "clip") {
          const url = player.urlOf(piece.media.clip);
          return (
            <video
              key={piece.shotId}
              ref={(el) => player.registerLayer(piece.shotId, el)}
              className="rough-cut__layer"
              src={url ?? undefined}
              muted
              playsInline
              preload="auto"
              aria-hidden="true"
              style={fit(piece.shotId)}
              onLoadedMetadata={(event) => measured(piece.shotId, event.currentTarget.videoWidth, event.currentTarget.videoHeight)}
            />
          );
        }
        if (piece.media.kind === "still") {
          const url = player.urlOf(piece.media.still);
          return (
            <div key={piece.shotId} ref={(el) => player.registerLayer(piece.shotId, el)} className="rough-cut__layer rough-cut__layer--still">
              {url ? <img src={url} alt="" style={fit(piece.shotId)} onLoad={(event) => measured(piece.shotId, event.currentTarget.naturalWidth, event.currentTarget.naturalHeight)} /> : null}
              {piece.media.held ? null : (
                <span className="rough-cut__hold">
                  {t("board.preview.heldStill", { defaultValue: "No clip yet · still held for {seconds} s", seconds: Math.round(piece.duration * 10) / 10 })}
                </span>
              )}
            </div>
          );
        }
        return (
          <div key={piece.shotId} ref={(el) => player.registerLayer(piece.shotId, el)} className="rough-cut__layer rough-cut__layer--card">
            <strong>{shotLabel(piece)}</strong>
            <span>{t("board.preview.noPicture", { defaultValue: "No picture yet · {seconds} s", seconds: Math.round(piece.duration * 10) / 10 })}</span>
          </div>
        );
      })}
      {logoUrl && logoVisibleAt(cut, timeS) ? <img className="rough-cut__brand-logo" src={logoUrl} alt="" style={logoStyle} /> : null}
      {current ? (
        <div className="rough-cut__badges">
          <span className="rough-cut__chip">{shotLabel(current)}</span>
          {current.draft ? (
            <span className="rough-cut__chip rough-cut__chip--draft" title={draftTitle}>
              {draft?.label ?? t("board.preview.draft", { defaultValue: "Draft" })}
            </span>
          ) : null}
        </div>
      ) : null}
      {caption ? (
        <p className={`rough-cut__caption rough-cut__caption--${position}`} style={captionStyle} dir="auto" aria-live="off">
          {caption}
        </p>
      ) : null}
      {!ready || waiting ? (
        <div className={`rough-cut__loading${ready ? " rough-cut__loading--waiting" : ""}`} role="status">
          <span>
            {load.total > 1
              ? t("board.preview.loading", { defaultValue: "Loading the film: {done} of {total} files", done: load.done, total: load.total })
              : t("mixer.transport.loadingCut", { defaultValue: "Loading the takes to play the film…" })}
          </span>
          <span className="rough-cut__loading-bar" aria-hidden="true">
            <span style={{ width: `${load.total ? (load.done / load.total) * 100 : 0}%` }} />
          </span>
        </div>
      ) : null}
    </div>
  );
}
