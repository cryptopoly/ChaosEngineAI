/**
 * The freestyle board's toolbar (S-M2): zoom out, the zoom level, zoom in, Fit; "Select several" for touch (each tap
 * adds or removes a card); Add pictures from files; how many cards are selected with Clear; shot variations (one shot
 * selected: Variations opens its panel, a sheet on a narrow screen, where a line says so since the side column with the
 * takes is below the board; several: More pictures… and More clips… for them, off while the lead holds the project);
 * and "Order these", which writes the film's shot order from where the cards sit (left to right, then top
 * to bottom) with one `reorder` op.
 */
import { useId, useRef } from "react";
import { useTranslation } from "react-i18next";
import { MinusIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import { useLeadHold } from "../lead/LeadHold";
import { OffReason } from "../OffReason";

export interface BoardToolbarProps {
  zoom: number;
  multi: boolean;
  selectedCount: number;
  /** Shots among the selection; two or more order only those. */
  selectedShots: number;
  canOrder: boolean;
  /** Why "Order" is off, shown beside it (STUDIO-1). */
  orderOff?: string | null;
  busy: boolean;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onFit: () => void;
  onMulti: (on: boolean) => void;
  onClear: () => void;
  onOrder: () => void;
  onAddFiles: (files: File[]) => void;
  /** Opens the one selected card's picture large; absent when the selection is not one card with a picture. */
  onOpenLarge?: () => void;
  /** Opens the Variations panel of the one selected shot; absent unless exactly one shot is selected. */
  onVariations?: () => void;
  /** Variations for the selected shots (two or more); absent otherwise. */
  onMorePictures?: () => void;
  onMoreClips?: () => void;
}

function FitIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" />
    </svg>
  );
}

export function BoardToolbar(props: BoardToolbarProps) {
  const { t } = useTranslation("studio");
  const files = useRef<HTMLInputElement>(null);
  const orderWhyId = useId();
  // While the lead works, nothing else is made in the project (D0230): the Make buttons say why they are off.
  const hold = useLeadHold();
  const { zoom, multi, selectedCount, selectedShots, canOrder, busy } = props;
  const orderWhy = busy || canOrder ? null : props.orderOff ?? null;
  return (
    <div className="board-toolbar" role="toolbar" aria-label={t("board.freestyle.toolbar", { defaultValue: "Board tools" })}>
      <div className="board-toolbar__group">
        <button type="button" className="secondary-button icon-button" aria-label={t("board.freestyle.zoomOut", { defaultValue: "Zoom out" })} title={t("board.freestyle.zoomOut", { defaultValue: "Zoom out" })} onClick={props.onZoomOut}>
          <MinusIcon aria-hidden="true" />
        </button>
        <span className="board-toolbar__zoom" aria-live="polite">{`${Math.round(zoom * 100)}%`}</span>
        <button type="button" className="secondary-button icon-button" aria-label={t("board.freestyle.zoomIn", { defaultValue: "Zoom in" })} title={t("board.freestyle.zoomIn", { defaultValue: "Zoom in" })} onClick={props.onZoomIn}>
          <PlusIcon aria-hidden="true" />
        </button>
        <button type="button" className="secondary-button" title={t("board.freestyle.fitTitle", { defaultValue: "Show every card" })} onClick={props.onFit}>
          <FitIcon /> {t("board.freestyle.fit", { defaultValue: "Fit" })}
        </button>
      </div>
      <div className="board-toolbar__group">
        <button type="button" className={`secondary-button${multi ? " is-on" : ""}`} aria-pressed={multi} onClick={() => props.onMulti(!multi)}>
          {t("board.freestyle.selectSeveral", { defaultValue: "Select several" })}
        </button>
        <button type="button" className="secondary-button" disabled={busy} onClick={() => files.current?.click()}>
          {t("board.freestyle.addPictures", { defaultValue: "Add pictures" })}
        </button>
        <input
          ref={files}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          hidden
          onChange={(event) => {
            const chosen = Array.from(event.target.files ?? []);
            event.target.value = "";
            if (chosen.length > 0) props.onAddFiles(chosen);
          }}
        />
      </div>
      <div className="board-toolbar__group board-toolbar__group--end">
        {selectedCount > 0 ? (
          <>
            <span className="muted-text" role="status">
              {t("board.freestyle.selected", { defaultValue: "{n, plural, one {# card selected} other {# cards selected}}", n: selectedCount })}
            </span>
            {/* On a narrow screen the side column with the shot's takes is below the board: say the way to them. */}
            {props.onVariations ? (
              <span className="muted-text board-toolbar__takes-hint">
                {t("board.freestyle.variationsHint", { defaultValue: "Variations shows this shot's takes." })}
              </span>
            ) : null}
            {props.onOpenLarge ? (
              <button type="button" className="secondary-button plan-quiet-button" onClick={props.onOpenLarge}>
                {t("viewer.open", { defaultValue: "Open large" })}
              </button>
            ) : null}
            {props.onVariations ? (
              <button type="button" className="secondary-button" onClick={props.onVariations}>
                {t("board.freestyle.variations", { defaultValue: "Variations" })}
              </button>
            ) : null}
            {props.onMorePictures ? (
              <button type="button" className="secondary-button" disabled={hold !== null} title={hold ?? undefined} onClick={props.onMorePictures}>
                {t("board.freestyle.morePictures", { defaultValue: "More pictures…" })}
              </button>
            ) : null}
            {props.onMoreClips ? (
              <button type="button" className="secondary-button" disabled={hold !== null} title={hold ?? undefined} onClick={props.onMoreClips}>
                {t("board.freestyle.moreClips", { defaultValue: "More clips…" })}
              </button>
            ) : null}
            <button type="button" className="secondary-button plan-quiet-button" onClick={props.onClear}>
              {t("board.freestyle.clear", { defaultValue: "Clear" })}
            </button>
          </>
        ) : null}
        <button
          type="button"
          className="primary-button"
          disabled={busy || !canOrder}
          aria-describedby={orderWhy ? orderWhyId : undefined}
          title={t("board.freestyle.orderTitle", { defaultValue: "Sets the film's shot order from where the cards sit: left to right, then top to bottom. Undo puts it back." })}
          onClick={props.onOrder}
        >
          {selectedShots >= 2
            ? t("board.freestyle.orderThese", { defaultValue: "Order these {n}", n: selectedShots })
            : t("board.freestyle.orderAll", { defaultValue: "Order all shots" })}
        </button>
        <OffReason id={orderWhyId} text={orderWhy} />
      </div>
    </div>
  );
}
