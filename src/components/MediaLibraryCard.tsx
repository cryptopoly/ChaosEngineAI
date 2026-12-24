/**
 * The shared card of the four libraries (Image Gallery, Video Gallery, Music Library, Voice Library; D0180):
 * an optional preview, select box, title, kind badge and meta line, optional preview text, chips, tags, a
 * player, an error line, then two actions and a menu. What differs per library (the picture or clip, exports,
 * tags, waveform) comes in as slots.
 */
import i18next from "i18next";
import type { DragEventHandler, ReactNode, Ref } from "react";
import { ActionMenu, type ActionMenuItem } from "./ActionMenu";

/** A button of the card's action row. */
export interface MediaCardAction {
  id: string;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  title?: string;
  danger?: boolean;
}

/** The card shows this many of `buttons`; the rest open from the menu. */
export const MEDIA_CARD_BUTTONS = 2;

export interface MediaLibraryCardProps {
  /** Usually a string; the Music Library passes an inline rename field. */
  title: ReactNode;
  /** Kind label shown before the meta line, e.g. "Transcript". */
  badge?: string;
  /** Pre-joined meta line, e.g. "2 Nov 2026 · 0:30". */
  meta: string;
  preview?: string;
  /** Leave the three select props out for a card with no select box (the picture and clip galleries). */
  selected?: boolean;
  onSelect?: (on: boolean) => void;
  /** Accessible name of the select box. */
  selectLabel?: string;
  tags?: string[];
  /** Replaces the plain tag list (the Music Library edits tags in place). */
  tagsSlot?: ReactNode;
  player?: ReactNode;
  error?: string | null;
  /** Free-form controls in a button row. Prefer `buttons` and `menu`: a card shows two actions and a menu. */
  actions?: ReactNode;
  draggable?: boolean;
  onDragStart?: DragEventHandler<HTMLElement>;
  /** The picture, clip or poster frame, above the text (beside it in the list layout). */
  media?: ReactNode;
  /** Chips under the meta line (project, runtime, sound). */
  chips?: ReactNode;
  /** A muted line of figures (size, steps, seed). */
  detail?: ReactNode;
  /** Anything else the card says (a runtime note, help for a gated model). */
  body?: ReactNode;
  /** The card's actions in order of use: the first two are buttons, the others open from the menu. */
  buttons?: MediaCardAction[];
  /** More menu items, after the overflow of `buttons`. */
  menu?: ActionMenuItem[];
  /** Accessible name of the menu button. */
  menuLabel?: string;
  /** Under the action row (the storyboard menu once it was asked for, an inline form). */
  footer?: ReactNode;
  className?: string;
  cardRef?: Ref<HTMLElement>;
}

export function MediaLibraryCard({
  title,
  badge,
  meta,
  preview,
  selected = false,
  onSelect,
  selectLabel,
  tags,
  tagsSlot,
  player,
  error,
  actions,
  draggable,
  onDragStart,
  media,
  chips,
  detail,
  body,
  buttons = [],
  menu = [],
  menuLabel = i18next.t("common:actions.more", { defaultValue: "More actions" }),
  footer,
  className,
  cardRef,
}: MediaLibraryCardProps) {
  const shown = buttons.slice(0, MEDIA_CARD_BUTTONS);
  const menuItems: ActionMenuItem[] = [
    ...buttons.slice(MEDIA_CARD_BUTTONS).map((button) => ({
      id: button.id,
      label: button.label,
      onSelect: button.onClick,
      disabled: button.disabled,
      danger: button.danger,
    })),
    ...menu,
  ];
  const hasActionRow = shown.length > 0 || menuItems.length > 0;
  return (
    <article
      ref={cardRef}
      className={`media-library-card${selected ? " media-library-card--selected" : ""} gallery-card${className ? ` ${className}` : ""}`}
      draggable={draggable}
      onDragStart={onDragStart}
    >
      {media ? <div className="gallery-card__preview">{media}</div> : null}
      <div className="gallery-card__main">
        <div className="media-library-card__head">
          {onSelect ? (
            <input type="checkbox" checked={selected} onChange={(e) => onSelect(e.target.checked)} aria-label={selectLabel} />
          ) : null}
          <div className="media-library-card__title">
            <strong>{title}</strong>
            <span className="muted-text media-library-card__meta">
              {badge ? <span className="badge subtle">{badge}</span> : null}
              {badge ? " " : null}
              {meta}
            </span>
          </div>
        </div>
        {chips ? <div className="gallery-card__chips">{chips}</div> : null}
        {preview ? <p className="media-library-card__preview">{preview}</p> : null}
        {tagsSlot ?? null}
        {!tagsSlot && tags && tags.length > 0 ? (
          <ul className="media-library-card__tags">
            {tags.map((tag) => (
              <li key={tag} className="badge subtle">
                {tag}
              </li>
            ))}
          </ul>
        ) : null}
        {detail ? <p className="gallery-card__detail">{detail}</p> : null}
        {body}
        {player}
        {error ? (
          <p className="media-library-card__error" role="alert">
            {error}
          </p>
        ) : null}
      </div>
      <div className="gallery-card__footer">
        {hasActionRow ? (
          <div className="gallery-card__actions">
            {shown.map((button) => (
              <button
                key={button.id}
                type="button"
                className={`secondary-button${button.danger ? " danger-button" : ""}`}
                disabled={button.disabled}
                title={button.title}
                data-action={button.id}
                onClick={button.onClick}
              >
                {button.label}
              </button>
            ))}
            {menuItems.length > 0 ? <ActionMenu label={menuLabel} items={menuItems} /> : null}
          </div>
        ) : null}
        {footer}
        {actions !== undefined ? <div className="button-row">{actions}</div> : null}
      </div>
    </article>
  );
}
