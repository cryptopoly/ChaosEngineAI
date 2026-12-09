/**
 * Where a Studio shows what it made: the latest result large, with two
 * buttons and a menu for the rest, then a strip of recent results ending in
 * an "Open gallery" tile. With nothing made yet it shows one sentence that
 * names the next step. The Studio supplies the media element (an image, a
 * video, a player); this component only lays it out.
 */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { ActionMenu, type ActionMenuItem } from "../ActionMenu";
import "./studio.css";

export interface StudioResultAction {
  id: string;
  label: string;
  onSelect: () => void;
  disabled?: boolean;
  /** Tooltip of the button, e.g. what Again does. */
  title?: string;
}

export interface StudioRecentItem {
  id: string;
  /** Accessible name of the thumbnail button, e.g. the prompt. */
  label: string;
  /** The thumbnail: an <img>, a poster frame, a waveform. */
  thumb: ReactNode;
}

export interface StudioResultAreaProps {
  /** Accessible name of the region, e.g. "Latest image". */
  label: string;
  /** The latest (or picked) result. Null or undefined shows the empty state. */
  media?: ReactNode;
  /** One line under the result: prompt, model, size, time. */
  caption?: string;
  /** The first two become buttons; any further ones join `menu`. */
  actions?: readonly StudioResultAction[];
  menu?: readonly ActionMenuItem[];
  /** More than two buttons, where a Studio has room. */
  buttonLimit?: number;
  /** A small note about the result (what the engine did), shown under it. */
  note?: ReactNode;
  /** Progress or an error for the run in flight, shown above the result. */
  status?: ReactNode;
  recent?: readonly StudioRecentItem[];
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  onOpenGallery?: () => void;
  /** Text of the gallery tile; "Open gallery" when left out (Music and Voice say Library). */
  galleryLabel?: string;
  /** One sentence naming the next step, shown when there is no result. */
  emptyText: string;
  /** At most one button beside the empty sentence, e.g. "Open Models". */
  emptyAction?: ReactNode;
}

/** Buttons shown beside the result; the rest of a Studio's actions live in the menu. */
export const RESULT_BUTTON_LIMIT = 2;

/** Splits a Studio's actions into the buttons and the menu, keeping every action reachable. */
export function splitResultActions(
  actions: readonly StudioResultAction[] = [],
  menu: readonly ActionMenuItem[] = [],
  limit: number = RESULT_BUTTON_LIMIT,
): { buttons: StudioResultAction[]; menuItems: ActionMenuItem[] } {
  return {
    buttons: actions.slice(0, limit),
    menuItems: [...actions.slice(limit), ...menu],
  };
}

export function StudioResultArea({
  label,
  media,
  caption,
  actions,
  menu,
  buttonLimit,
  note,
  status,
  recent = [],
  selectedId,
  onSelect,
  onOpenGallery,
  galleryLabel,
  emptyText,
  emptyAction,
}: StudioResultAreaProps) {
  const { t } = useTranslation("studio");
  const { buttons, menuItems } = splitResultActions(actions, menu, buttonLimit);
  const hasResult = media != null && media !== false;

  return (
    <section className="studio-result" aria-label={label}>
      {status ? <div className="studio-result__status">{status}</div> : null}
      {hasResult ? (
        <>
          <div className="studio-result__latest">
            <div className="studio-result__media">{media}</div>
            <div className="studio-result__bar">
              {caption ? <p className="studio-result__caption">{caption}</p> : null}
              <div className="studio-result__actions">
                {buttons.map((action) => (
                  <button key={action.id} type="button" className="secondary-button" disabled={action.disabled} title={action.title} onClick={action.onSelect}>
                    {action.label}
                  </button>
                ))}
                {menuItems.length > 0 ? (
                  <ActionMenu label={t("studioKit.moreActions", { defaultValue: "More actions" })} items={menuItems} />
                ) : null}
              </div>
            </div>
          </div>
          {note ? <div className="studio-result__note">{note}</div> : null}
          {recent.length > 0 || onOpenGallery ? (
            <ul className="studio-result__strip" aria-label={t("resultArea.recent", { defaultValue: "Recent results" })}>
              {recent.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    className={`studio-result__thumb${item.id === selectedId ? " is-selected" : ""}`}
                    aria-label={item.label}
                    aria-pressed={item.id === selectedId}
                    onClick={() => onSelect?.(item.id)}
                  >
                    {item.thumb}
                  </button>
                </li>
              ))}
              {onOpenGallery ? (
                <li>
                  <button type="button" className="studio-result__thumb studio-result__gallery" onClick={onOpenGallery}>
                    {galleryLabel ?? t("resultArea.openGallery", { defaultValue: "Open gallery" })}
                  </button>
                </li>
              ) : null}
            </ul>
          ) : null}
        </>
      ) : (
        <div className="empty-state studio-result__empty">
          <p>{emptyText}</p>
          {emptyAction}
        </div>
      )}
    </section>
  );
}
